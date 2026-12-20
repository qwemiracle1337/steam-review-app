"""Explicit Spark schema, safe CSV ingestion, anomaly cleaning, and review-bombing OLAP mart."""

from __future__ import annotations

import pathlib
from typing import Any

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import (
    BooleanType,
    DoubleType,
    IntegerType,
    LongType,
    StringType,
    StructField,
    StructType,
)

# Exact 23-column order in Kaggle najzeko/steam-reviews-2021 (steam_reviews.csv)
# Columns with dots (author.*) are renamed immediately to author_* to avoid Spark struct resolution issues.
RAW_COLUMN_NAMES: list[str] = [
    "row_idx",
    "app_id",
    "app_name",
    "review_id",
    "language",
    "review",
    "timestamp_created",
    "timestamp_updated",
    "recommended",
    "votes_helpful",
    "votes_funny",
    "weighted_vote_score",
    "comment_count",
    "steam_purchase",
    "received_for_free",
    "written_during_early_access",
    "author_steamid",
    "author_num_games_owned",
    "author_num_reviews",
    "author_playtime_forever",
    "author_playtime_last_two_weeks",
    "author_playtime_at_review",
    "author_last_played",
]

STEAM_REVIEWS_SCHEMA = StructType(
    [
        StructField("row_idx", LongType(), True),
        StructField("app_id", IntegerType(), True),
        StructField("app_name", StringType(), True),
        StructField("review_id", LongType(), True),
        StructField("language", StringType(), True),
        StructField("review", StringType(), True),
        StructField("timestamp_created", LongType(), True),
        StructField("timestamp_updated", LongType(), True),
        StructField("recommended", BooleanType(), True),
        StructField("votes_helpful", LongType(), True),
        StructField("votes_funny", LongType(), True),
        StructField("weighted_vote_score", DoubleType(), True),
        StructField("comment_count", LongType(), True),
        StructField("steam_purchase", BooleanType(), True),
        StructField("received_for_free", BooleanType(), True),
        StructField("written_during_early_access", BooleanType(), True),
        StructField("author_steamid", LongType(), True),
        StructField("author_num_games_owned", LongType(), True),
        StructField("author_num_reviews", LongType(), True),
        StructField("author_playtime_forever", DoubleType(), True),
        StructField("author_playtime_last_two_weeks", DoubleType(), True),
        StructField("author_playtime_at_review", DoubleType(), True),
        StructField("author_last_played", DoubleType(), True),
    ]
)

# Columns strictly excluded from cold-start ML features to prevent target / temporal leakage.
LEAKAGE_COLUMNS: tuple[str, ...] = (
    "votes_helpful",
    "votes_funny",
    "weighted_vote_score",
    "comment_count",
    "timestamp_updated",
    "author_playtime_forever",
    "author_playtime_last_two_weeks",
    "author_last_played",
    "author_steamid",
    "row_idx",
    "review_id",
)

# Author counters captured at scraping time (Jan 2021) rather than review timestamp.
# We explicitly test models WITH and WITHOUT these columns to measure potential snapshot bias.
SNAPSHOT_SENSITIVE_COLUMNS: tuple[str, ...] = (
    "author_num_games_owned",
    "author_num_reviews",
)


def read_steam_csv(
    spark: SparkSession,
    csv_path: str | pathlib.Path,
    repartition_n: int | None = None,
) -> DataFrame:
    """Read raw steam_reviews.csv using explicit StructType and multiLine CSV parsing.

    Note: multiLine=True is required because Steam reviews contain embedded newlines inside quoted
    text fields. Because multiLine disables file splitting in Spark, we immediately repartition
    if repartition_n is provided so downstream transformations execute in parallel across all cores.
    """
    df = (
        spark.read.format("csv")
        .schema(STEAM_REVIEWS_SCHEMA)
        .option("header", "true")
        .option("multiLine", "true")
        .option("quote", '"')
        .option("escape", '"')
        .option("mode", "PERMISSIVE")
        .option("maxCharsPerColumn", "100000")
        .load(str(csv_path))
    )
    if repartition_n and repartition_n > 1:
        df = df.repartition(repartition_n)
    return df


def convert_csv_to_parquet_duckdb(
    csv_path: str | pathlib.Path,
    out_dir: str | pathlib.Path,
    row_group_size: int = 250_000,
) -> pathlib.Path:
    """Fast streaming CSV -> Parquet pre-conversion via DuckDB (avoids single-thread Spark multiLine bottleneck).

    Preserves exact column names/types matching STEAM_REVIEWS_SCHEMA and writes snappy-compressed Parquet.
    """
    import duckdb

    out_path = pathlib.Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    target_file = out_path / "steam_reviews_stage.parquet"

    con = duckdb.connect()
    con.execute("PRAGMA disable_progress_bar;")
    cols_map = ", ".join(f"'column{i:02d}': 'VARCHAR'" for i in range(23))
    try:
        con.execute(
            f"""
            COPY (
                SELECT
                    TRY_CAST(column00 AS BIGINT)  AS row_idx,
                    TRY_CAST(column01 AS INTEGER) AS app_id,
                    CAST(column02 AS VARCHAR)     AS app_name,
                    TRY_CAST(column03 AS BIGINT)  AS review_id,
                    CAST(column04 AS VARCHAR)     AS language,
                    CAST(column05 AS VARCHAR)     AS review,
                    TRY_CAST(column06 AS BIGINT)  AS timestamp_created,
                    TRY_CAST(column07 AS BIGINT)  AS timestamp_updated,
                    TRY_CAST(column08 AS BOOLEAN) AS recommended,
                    TRY_CAST(column09 AS BIGINT)  AS votes_helpful,
                    TRY_CAST(column10 AS BIGINT)  AS votes_funny,
                    TRY_CAST(column11 AS DOUBLE)  AS weighted_vote_score,
                    TRY_CAST(column12 AS BIGINT)  AS comment_count,
                    TRY_CAST(column13 AS BOOLEAN) AS steam_purchase,
                    TRY_CAST(column14 AS BOOLEAN) AS received_for_free,
                    TRY_CAST(column15 AS BOOLEAN) AS written_during_early_access,
                    TRY_CAST(column16 AS BIGINT)  AS author_steamid,
                    TRY_CAST(column17 AS BIGINT)  AS author_num_games_owned,
                    TRY_CAST(column18 AS BIGINT)  AS author_num_reviews,
                    TRY_CAST(column19 AS DOUBLE)  AS author_playtime_forever,
                    TRY_CAST(column20 AS DOUBLE)  AS author_playtime_last_two_weeks,
                    TRY_CAST(column21 AS DOUBLE)  AS author_playtime_at_review,
                    TRY_CAST(column22 AS DOUBLE)  AS author_last_played
                FROM read_csv(
                    '{pathlib.Path(csv_path).as_posix()}',
                    columns={{{cols_map}}},
                    header=false,
                    skip=1,
                    delim=',',
                    quote='"',
                    escape='"',
                    null_padding=true,
                    ignore_errors=true,
                    max_line_size=16777216,
                    parallel=false
                )
            )
            TO '{target_file.as_posix()}'
            (FORMAT PARQUET, COMPRESSION SNAPPY, ROW_GROUP_SIZE {row_group_size});
            """
        )
    finally:
        con.close()

    return target_file


def clean_steam_reviews(df: DataFrame) -> tuple[DataFrame, dict[str, Any]]:
    """Clean known anomalies of Steam Reviews 2021 and return (clean_df, cleaning_stats).

    Anomalies handled:
    1. Corrupted/overflow votes_helpful (< 0 or >= 1_000_000, incl. unsigned int ~4.398T).
    2. Unrealistic author counters (>= 1_000_000 games or reviews).
    3. Empty or ultra-short review texts (null or trimmed length <= 5 chars).
    4. Invalid or out-of-range timestamps (keep calendar years 2013..2021).
    """
    with_dates = (
        df.withColumn("review_ts", F.to_timestamp(F.from_unixtime(F.col("timestamp_created"))))
        .withColumn("review_date", F.to_date(F.col("review_ts")))
        .withColumn("year", F.year(F.col("review_date")))
        .withColumn("review_trimmed", F.trim(F.coalesce(F.col("review"), F.lit(""))))
    )

    bad_votes = F.col("votes_helpful").isNull() | (F.col("votes_helpful") < 0) | (F.col("votes_helpful") >= 1_000_000)
    bad_author_games = F.col("author_num_games_owned").isNotNull() & (
        (F.col("author_num_games_owned") < 0) | (F.col("author_num_games_owned") >= 1_000_000)
    )
    bad_author_reviews = F.col("author_num_reviews").isNotNull() & (
        (F.col("author_num_reviews") < 0) | (F.col("author_num_reviews") >= 1_000_000)
    )
    bad_text = F.length(F.col("review_trimmed")) <= 5
    bad_year = F.col("year").isNull() | (F.col("year") < 2013) | (F.col("year") > 2021)

    valid_row = (~bad_votes) & (~bad_author_games) & (~bad_author_reviews) & (~bad_text) & (~bad_year)

    agg = with_dates.agg(
        F.count(F.lit(1)).alias("total_raw"),
        F.sum(bad_votes.cast("long")).alias("dropped_bad_votes_helpful"),
        F.sum(bad_author_games.cast("long")).alias("dropped_bad_author_games"),
        F.sum(bad_author_reviews.cast("long")).alias("dropped_bad_author_reviews"),
        F.sum(bad_text.cast("long")).alias("dropped_short_or_empty_text"),
        F.sum(bad_year.cast("long")).alias("dropped_bad_timestamp_year"),
        F.sum(valid_row.cast("long")).alias("total_clean"),
    ).collect()[0]

    stats = {k: int(agg[k] or 0) for k in agg.asDict().keys()}
    stats["total_dropped"] = stats["total_raw"] - stats["total_clean"]
    stats["kept_pct"] = round(stats["total_clean"] / max(1, stats["total_raw"]) * 100.0, 2)

    clean_df = (
        with_dates.filter(valid_row)
        .withColumn("review", F.col("review_trimmed"))
        .drop("review_trimmed")
        .withColumn("label", F.when(F.col("votes_helpful") >= 1, F.lit(1)).otherwise(F.lit(0)))
    )
    return clean_df, stats


def build_review_bombing_mart(
    clean_df: DataFrame,
    min_daily_reviews: int = 30,
    z_threshold: float = 3.0,
) -> DataFrame:
    """Build daily per-game sentiment mart with 30-day rolling Z-score review-bombing detector."""
    daily = (
        clean_df.groupBy("app_id", "app_name", "review_date", "year")
        .agg(
            F.count(F.lit(1)).alias("daily_reviews"),
            F.sum(F.when(~F.col("recommended"), F.lit(1)).otherwise(F.lit(0))).alias("neg_reviews"),
            F.avg(F.col("label").cast("double")).alias("helpful_rate"),
            F.avg(F.length(F.col("review")).cast("double")).alias("avg_review_len"),
        )
        .withColumn("neg_share", F.col("neg_reviews") / F.col("daily_reviews"))
        .withColumn("day_epoch", F.unix_timestamp(F.col("review_date").cast("timestamp")))
    )

    # 30-day trailing window excluding current day (prevents current spike from inflating baseline)
    w_30d = (
        Window.partitionBy("app_id")
        .orderBy("day_epoch")
        .rangeBetween(-30 * 86400, -86400)
    )

    mart = (
        daily.withColumn("baseline_neg_mean", F.avg("neg_reviews").over(w_30d))
        .withColumn("baseline_neg_std", F.stddev_pop("neg_reviews").over(w_30d))
        .withColumn("baseline_days", F.count("neg_reviews").over(w_30d))
        .withColumn(
            "neg_z_score",
            F.when(
                (F.col("baseline_days") >= 7) & (F.col("baseline_neg_std") > 0),
                (F.col("neg_reviews") - F.col("baseline_neg_mean")) / F.col("baseline_neg_std"),
            ).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "is_review_bombing",
            (F.col("neg_z_score") >= F.lit(z_threshold))
            & (F.col("daily_reviews") >= F.lit(min_daily_reviews))
            & (F.col("neg_share") >= F.lit(0.5)),
        )
        .drop("day_epoch")
    )
    return mart
