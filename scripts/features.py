"""Cold-start feature engineering, balancing strategies, and Spark ML pipelines."""

from __future__ import annotations

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import (
    IDF,
    HashingTF,
    RegexTokenizer,
    StandardScaler,
    StopWordsRemover,
    VectorAssembler,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

NUMERIC_COLD_START_BASE: list[str] = [
    "review_len_log1p",
    "word_count_log1p",
    "caps_ratio",
    "exclam_count",
    "playtime_at_review_log1p",
    "playtime_missing_flag",
    "recommended_int",
    "steam_purchase_int",
    "received_for_free_int",
    "early_access_int",
]

NUMERIC_SNAPSHOT_AUTHOR: list[str] = [
    "num_games_log1p",
    "num_reviews_log1p",
]


def add_cold_start_features(df: DataFrame) -> DataFrame:
    """Compute strictly cold-start (publication-time) numerical & text-surface features.

    All numerical features are null-safe (coalesced to 0 with explicit missingness indicator for playtime).
    """
    text_col = F.coalesce(F.col("review"), F.lit(""))
    char_len = F.length(text_col).cast("double")
    upper_len = F.length(F.regexp_replace(text_col, "[^A-Z]", "")).cast("double")
    exclam_cnt = (F.length(text_col) - F.length(F.regexp_replace(text_col, "!", ""))).cast("double")
    word_cnt = F.size(F.split(F.trim(text_col), r"\s+")).cast("double")

    playtime_raw = F.col("author_playtime_at_review")
    playtime_clean = F.when(playtime_raw.isNull() | (playtime_raw < 0), F.lit(0.0)).otherwise(playtime_raw)

    games_raw = F.col("author_num_games_owned").cast("double")
    games_clean = F.when(games_raw.isNull() | (games_raw < 0), F.lit(0.0)).otherwise(games_raw)

    reviews_raw = F.col("author_num_reviews").cast("double")
    reviews_clean = F.when(reviews_raw.isNull() | (reviews_raw < 0), F.lit(0.0)).otherwise(reviews_raw)

    return (
        df.withColumn("review_len_log1p", F.log1p(char_len))
        .withColumn("word_count_log1p", F.log1p(F.greatest(word_cnt, F.lit(0.0))))
        .withColumn("caps_ratio", F.when(char_len > 0, upper_len / char_len).otherwise(F.lit(0.0)))
        .withColumn("exclam_count", F.least(exclam_cnt, F.lit(20.0)))
        .withColumn("playtime_missing_flag", F.when(playtime_raw.isNull(), F.lit(1.0)).otherwise(F.lit(0.0)))
        .withColumn("playtime_at_review_log1p", F.log1p(playtime_clean))
        .withColumn("num_games_log1p", F.log1p(games_clean))
        .withColumn("num_reviews_log1p", F.log1p(reviews_clean))
        .withColumn("recommended_int", F.coalesce(F.col("recommended").cast("double"), F.lit(0.0)))
        .withColumn("steam_purchase_int", F.coalesce(F.col("steam_purchase").cast("double"), F.lit(0.0)))
        .withColumn("received_for_free_int", F.coalesce(F.col("received_for_free").cast("double"), F.lit(0.0)))
        .withColumn("early_access_int", F.coalesce(F.col("written_during_early_access").cast("double"), F.lit(0.0)))
    )


def prepare_ml_splits(
    clean_df: DataFrame,
    censor_days: int = 30,
) -> tuple[DataFrame, DataFrame, DataFrame, dict]:
    """Filter English reviews, remove right-censored last N days, and perform time-based split.

    Splits:
      - train: 2018-01-01 .. 2019-12-31
      - val:   2020-01-01 .. 2020-06-30
      - test:  2020-07-01 .. (max_ts - censor_days)
    """
    en_df = clean_df.filter(F.col("language") == "english")
    max_ts = en_df.agg(F.max("timestamp_created")).collect()[0][0]
    cutoff_ts = int(max_ts) - censor_days * 86400
    en_uncensored = en_df.filter(F.col("timestamp_created") <= F.lit(cutoff_ts))

    featured = add_cold_start_features(en_uncensored)

    train_df = featured.filter((F.col("review_date") >= "2018-01-01") & (F.col("review_date") <= "2019-12-31"))
    val_df = featured.filter((F.col("review_date") >= "2020-01-01") & (F.col("review_date") <= "2020-06-30"))
    test_df = featured.filter(F.col("review_date") >= "2020-07-01")

    meta = {
        "max_timestamp_created": int(max_ts),
        "right_censor_cutoff_ts": cutoff_ts,
        "censor_days": censor_days,
    }
    return train_df, val_df, test_df, meta


def stratified_sample_df(
    df: DataFrame,
    fraction: float,
    seed: int = 42,
) -> tuple[DataFrame, dict]:
    """Stratified sampling by label with before/after class balance verification."""
    before = {r["label"]: int(r["cnt"]) for r in df.groupBy("label").agg(F.count("*").alias("cnt")).collect()}
    sampled = df.stat.sampleBy("label", fractions={0: fraction, 1: fraction}, seed=seed)
    after = {r["label"]: int(r["cnt"]) for r in sampled.groupBy("label").agg(F.count("*").alias("cnt")).collect()}

    tot_b = max(1, sum(before.values()))
    tot_a = max(1, sum(after.values()))
    report = {
        "fraction": fraction,
        "before_total": tot_b,
        "after_total": tot_a,
        "before_pos_rate": round(before.get(1, 0) / tot_b, 5),
        "after_pos_rate": round(after.get(1, 0) / tot_a, 5),
        "abs_diff_pp": round(abs(before.get(1, 0) / tot_b - after.get(1, 0) / tot_a) * 100.0, 4),
    }
    return sampled, report


def add_class_weights(train_df: DataFrame) -> DataFrame:
    """Attach inverse-frequency classWeight column strictly on train_df."""
    counts = {r["label"]: int(r["cnt"]) for r in train_df.groupBy("label").agg(F.count("*").alias("cnt")).collect()}
    total = counts.get(0, 0) + counts.get(1, 0)
    w0 = total / (2.0 * max(1, counts.get(0, 1)))
    w1 = total / (2.0 * max(1, counts.get(1, 1)))
    return train_df.withColumn(
        "class_weight",
        F.when(F.col("label") == 1, F.lit(float(w1))).otherwise(F.lit(float(w0))),
    )


def undersample_majority(train_df: DataFrame, seed: int = 42) -> DataFrame:
    """Downsample majority class (label=0) to match minority class (label=1) strictly on train_df."""
    counts = {r["label"]: int(r["cnt"]) for r in train_df.groupBy("label").agg(F.count("*").alias("cnt")).collect()}
    n0 = max(1, counts.get(0, 1))
    n1 = max(1, counts.get(1, 1))
    ratio = min(1.0, n1 / n0)
    maj = train_df.filter(F.col("label") == 0).sample(withReplacement=False, fraction=ratio, seed=seed)
    mnr = train_df.filter(F.col("label") == 1)
    return maj.unionByName(mnr)


def get_numeric_feature_cols(include_snapshot_author: bool = True) -> list[str]:
    if include_snapshot_author:
        return NUMERIC_COLD_START_BASE + NUMERIC_SNAPSHOT_AUTHOR
    return list(NUMERIC_COLD_START_BASE)


def build_text_tabular_lr_pipeline(
    num_features: int = 16384,
    reg_param: float = 0.01,
    elastic_net_param: float = 0.0,
    max_iter: int = 40,
    weight_col: str | None = None,
    include_snapshot_author: bool = True,
) -> Pipeline:
    """TF-IDF text features + scaled tabular cold-start features + LogisticRegression.

    Uses StandardScaler(withMean=False, withStd=True) to preserve sparse vector efficiency.
    """
    num_cols = get_numeric_feature_cols(include_snapshot_author)

    tokenizer = RegexTokenizer(inputCol="review", outputCol="tokens", pattern=r"\W+", minTokenLength=2)
    remover = StopWordsRemover(inputCol="tokens", outputCol="filtered_tokens")
    hashing_tf = HashingTF(inputCol="filtered_tokens", outputCol="raw_tf", numFeatures=num_features)
    idf = IDF(inputCol="raw_tf", outputCol="tfidf_features", minDocFreq=5)

    num_assembler = VectorAssembler(inputCols=num_cols, outputCol="num_vec_raw", handleInvalid="keep")
    num_scaler = StandardScaler(inputCol="num_vec_raw", outputCol="num_vec_scaled", withMean=False, withStd=True)

    full_assembler = VectorAssembler(
        inputCols=["tfidf_features", "num_vec_scaled"],
        outputCol="features",
        handleInvalid="keep",
    )

    lr_kwargs = dict(
        featuresCol="features",
        labelCol="label",
        regParam=reg_param,
        elasticNetParam=elastic_net_param,
        maxIter=max_iter,
    )
    if weight_col:
        lr_kwargs["weightCol"] = weight_col

    lr = LogisticRegression(**lr_kwargs)
    return Pipeline(stages=[tokenizer, remover, hashing_tf, idf, num_assembler, num_scaler, full_assembler, lr])


def build_tabular_gbt_pipeline(
    max_depth: int = 5,
    max_iter: int = 25,
    include_snapshot_author: bool = True,
) -> Pipeline:
    """Non-linear tabular baseline (GBTClassifier on cold-start numeric/boolean signals)."""
    num_cols = get_numeric_feature_cols(include_snapshot_author)
    assembler = VectorAssembler(inputCols=num_cols, outputCol="features", handleInvalid="keep")
    gbt = GBTClassifier(
        featuresCol="features",
        labelCol="label",
        maxDepth=max_depth,
        maxIter=max_iter,
        seed=42,
    )
    return Pipeline(stages=[assembler, gbt])
