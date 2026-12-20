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


V2_TEXT_STRUCT_COLS: list[str] = [
    "line_count_log1p",
    "has_bbcode",
    "has_pros_cons",
    "question_count",
    "avg_word_len",
    "digit_ratio",
]

V2_GAME_CONTEXT_COLS: list[str] = [
    "game_age_log1p",
    "game_rev_30d_log1p",
    "game_rev_7d_log1p",
    "game_surge_ratio",
    "game_neg_share_30d",
    "game_hist_helpful_rate",
    "len_vs_game_log_ratio",
    "pt_vs_game_log_ratio",
    "is_contrarian",
    "neg_x_len",
    "author_reviews_per_game",
    "playtime_ratio_to_len",
    "hour_sin",
    "hour_cos",
]


def get_v2_feature_cols() -> list[str]:
    """Return full v2 strictly cold-start feature set (v1 + text structure + past-only game context)."""
    return NUMERIC_COLD_START_BASE + NUMERIC_SNAPSHOT_AUTHOR + V2_TEXT_STRUCT_COLS + V2_GAME_CONTEXT_COLS


def compute_v2_features_pandas(df):
    """Build v1 + v2 strictly cold-start features on a Pandas DataFrame (with zero future leakage).

    Rolling game-context features are aggregated strictly over prior days:
      - 7d / 30d traffic, negativity, length & playtime: [d-30, d-1] and [d-7, d-1]
      - historical smoothed helpful rate: [d-365, d-30] (30-day lag avoids right-censoring overlap)
    """
    import numpy as np
    import pandas as pd

    out = df.copy()
    txt = out["review"].fillna("").astype(str)
    char_len = txt.str.len().astype(np.float32)
    word_cnt = txt.str.split().str.len().astype(np.float32)
    upper_cnt = txt.str.count(r"[A-Z]").astype(np.float32)
    exclam_cnt = txt.str.count("!").clip(upper=20).astype(np.float32)
    quest_cnt = txt.str.count(r"\?").clip(upper=20).astype(np.float32)
    line_cnt = txt.str.count("\n").astype(np.float32)
    digit_cnt = txt.str.count(r"\d").astype(np.float32)

    has_bbcode = txt.str.contains(r"\[(?:h1|h2|b|u|i|list|\*|url|spoiler)\]", case=False, regex=True).astype(np.float32)
    has_pros_cons = txt.str.contains(
        r"(?:\bpros\b|\bcons\b|\bverdict\b|\btl;?dr\b|\d{1,2}/10|(?:^|\n)\s*[-*]\s)",
        case=False,
        regex=True,
    ).astype(np.float32)

    pt_raw = pd.to_numeric(out["author_playtime_at_review"], errors="coerce")
    pt_missing = pt_raw.isna().astype(np.float32)
    pt_clean = pt_raw.fillna(0.0).clip(lower=0.0).astype(np.float32)

    games_clean = pd.to_numeric(out["author_num_games_owned"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32)
    revs_clean = pd.to_numeric(out["author_num_reviews"], errors="coerce").fillna(0.0).clip(lower=0.0).astype(np.float32)

    out["review_len_log1p"] = np.log1p(char_len)
    out["word_count_log1p"] = np.log1p(word_cnt)
    out["caps_ratio"] = np.where(char_len > 0, upper_cnt / np.maximum(char_len, 1.0), 0.0).astype(np.float32)
    out["exclam_count"] = exclam_cnt
    out["playtime_at_review_log1p"] = np.log1p(pt_clean)
    out["playtime_missing_flag"] = pt_missing
    out["recommended_int"] = out["recommended"].fillna(False).astype(np.float32)
    out["steam_purchase_int"] = out["steam_purchase"].fillna(False).astype(np.float32)
    out["received_for_free_int"] = out["received_for_free"].fillna(False).astype(np.float32)
    out["early_access_int"] = out["written_during_early_access"].fillna(False).astype(np.float32)
    out["num_games_log1p"] = np.log1p(games_clean)
    out["num_reviews_log1p"] = np.log1p(revs_clean)

    # v2 text structure
    out["line_count_log1p"] = np.log1p(line_cnt)
    out["has_bbcode"] = has_bbcode
    out["has_pros_cons"] = has_pros_cons
    out["question_count"] = quest_cnt
    out["avg_word_len"] = (char_len / np.maximum(word_cnt, 1.0)).clip(upper=30.0).astype(np.float32)
    out["digit_ratio"] = np.where(char_len > 0, digit_cnt / np.maximum(char_len, 1.0), 0.0).astype(np.float32)

    # Strictly past-only rolling daily game statistics
    out["review_date"] = pd.to_datetime(out["review_date"])
    out["_char_len"] = char_len
    out["_pt_clean"] = pt_clean
    out["_neg_int"] = 1.0 - out["recommended_int"]

    daily = (
        out.groupby(["app_id", "review_date"], as_index=False)
        .agg(
            d_rev=("label", "size"),
            d_neg=("_neg_int", "sum"),
            d_len=("_char_len", "sum"),
            d_pt=("_pt_clean", "sum"),
            d_hlp=("label", "sum"),
        )
        .sort_values(["app_id", "review_date"])
    )

    first_dt = daily.groupby("app_id")["review_date"].transform("min")
    daily["game_age_days"] = (daily["review_date"] - first_dt).dt.days.clip(lower=0).astype(np.float32)

    # Compute time-based rolling sums strictly over prior days via daily reindex per app_id or shifted rolling
    g = daily.set_index("review_date").groupby("app_id", sort=False)

    r30 = g[["d_rev", "d_neg", "d_len", "d_pt"]].rolling("30D", closed="left").sum().reset_index()
    r7 = g[["d_rev"]].rolling("7D", closed="left").sum().reset_index().rename(columns={"d_rev": "rev_7d"})
    r365 = g[["d_rev", "d_hlp"]].rolling("365D", closed="left").sum().reset_index().rename(columns={"d_rev": "rev_365d", "d_hlp": "hlp_365d"})
    r30_hlp = g[["d_rev", "d_hlp"]].rolling("30D", closed="left").sum().reset_index().rename(columns={"d_rev": "rev_30d_b", "d_hlp": "hlp_30d_b"})

    daily = daily[["app_id", "review_date", "game_age_days"]].reset_index(drop=True)
    daily["rev_30d"] = r30["d_rev"].fillna(0.0).to_numpy(dtype=np.float32)
    daily["neg_30d"] = r30["d_neg"].fillna(0.0).to_numpy(dtype=np.float32)
    daily["len_30d"] = r30["d_len"].fillna(0.0).to_numpy(dtype=np.float32)
    daily["pt_30d"] = r30["d_pt"].fillna(0.0).to_numpy(dtype=np.float32)
    daily["rev_7d"] = r7["rev_7d"].fillna(0.0).to_numpy(dtype=np.float32)

    # Historical helpful rate strictly on [d-365, d-30] (lagged by 30d so no right-censoring overlap)
    rev_past = (r365["rev_365d"].fillna(0.0) - r30_hlp["rev_30d_b"].fillna(0.0)).clip(lower=0.0).to_numpy(dtype=np.float32)
    hlp_past = (r365["hlp_365d"].fillna(0.0) - r30_hlp["hlp_30d_b"].fillna(0.0)).clip(lower=0.0).to_numpy(dtype=np.float32)

    daily["game_age_log1p"] = np.log1p(daily["game_age_days"].clip(upper=365.0))
    daily["game_rev_30d_log1p"] = np.log1p(daily["rev_30d"])
    daily["game_rev_7d_log1p"] = np.log1p(daily["rev_7d"])
    daily["game_surge_ratio"] = ((daily["rev_7d"] / 7.0) / ((daily["rev_30d"] / 30.0) + 1.0)).clip(upper=20.0).astype(np.float32)
    daily["game_neg_share_30d"] = np.where(daily["rev_30d"] > 0, daily["neg_30d"] / np.maximum(daily["rev_30d"], 1.0), 0.15).astype(np.float32)
    daily["game_avg_len_30d"] = np.where(daily["rev_30d"] > 0, daily["len_30d"] / np.maximum(daily["rev_30d"], 1.0), 200.0).astype(np.float32)
    daily["game_avg_pt_30d"] = np.where(daily["rev_30d"] > 0, daily["pt_30d"] / np.maximum(daily["rev_30d"], 1.0), 1000.0).astype(np.float32)

    # Drift-invariant relative historical helpful rate: ratio to global past helpful rate on [d-365, d-30]
    glob = (
        daily.groupby("review_date", as_index=False)
        .agg(g_rev=("rev_30d", "sum"))
        .sort_values("review_date")
    )
    raw_hlp_rate = ((hlp_past + 15.0 * 0.25) / (rev_past + 15.0)).astype(np.float32)
    daily["_raw_hlp_rate"] = raw_hlp_rate
    date_med_rate = daily.groupby("review_date")["_raw_hlp_rate"].transform("median").clip(lower=0.05)
    daily["game_hist_helpful_rate"] = (daily["_raw_hlp_rate"] / date_med_rate).clip(0.2, 4.0).astype(np.float32)
    daily.drop(columns=["_raw_hlp_rate"], inplace=True)

    join_cols = [
        "app_id",
        "review_date",
        "game_age_log1p",
        "game_rev_30d_log1p",
        "game_rev_7d_log1p",
        "game_surge_ratio",
        "game_neg_share_30d",
        "game_avg_len_30d",
        "game_avg_pt_30d",
        "game_hist_helpful_rate",
    ]
    out = out.merge(daily[join_cols], on=["app_id", "review_date"], how="left")

    out["len_vs_game_log_ratio"] = (out["review_len_log1p"] - np.log1p(out["game_avg_len_30d"].clip(lower=1.0))).astype(np.float32)
    out["pt_vs_game_log_ratio"] = (out["playtime_at_review_log1p"] - np.log1p(out["game_avg_pt_30d"].clip(lower=1.0))).astype(np.float32)
    out["is_contrarian"] = np.abs(out["recommended_int"] - (1.0 - out["game_neg_share_30d"])).astype(np.float32)
    out["neg_x_len"] = ((1.0 - out["recommended_int"]) * out["review_len_log1p"]).astype(np.float32)
    out["author_reviews_per_game"] = (revs_clean / (games_clean + 1.0)).clip(upper=10.0).astype(np.float32)
    out["playtime_ratio_to_len"] = (out["playtime_at_review_log1p"] / (out["review_len_log1p"] + 1.0)).astype(np.float32)

    ts = pd.to_numeric(out["timestamp_created"], errors="coerce").fillna(0).astype(np.int64)
    hour = ((ts % 86400) / 3600.0).astype(np.float32)
    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)

    out.drop(columns=["_char_len", "_pt_clean", "_neg_int", "game_avg_len_30d", "game_avg_pt_30d"], inplace=True)
    return out
