-- =============================================================================
-- ClickHouse OLAP DDL & Analytical Queries for Steam Reviews 2021
-- Works with Yandex Managed Service for ClickHouse or local Docker (docker-compose.yml)
-- =============================================================================

CREATE DATABASE IF NOT EXISTS steam_analytics;

-- 1. Основная витрина очищенных отзывов (MergeTree)
CREATE TABLE IF NOT EXISTS steam_analytics.steam_reviews
(
    review_id                   Int64,
    app_id                      Int32,
    app_name                    LowCardinality(String),
    language                    LowCardinality(String),
    review_date                 Date,
    year                        UInt16,
    recommended                 UInt8,
    votes_helpful               Int64,
    label                       UInt8,
    steam_purchase              UInt8,
    received_for_free           UInt8,
    written_during_early_access UInt8,
    author_playtime_at_review   Float64,
    review_len                  UInt32
)
ENGINE = MergeTree
PARTITION BY toYear(review_date)
ORDER BY (app_id, review_date, language)
SETTINGS index_granularity = 8192;

-- 2. Загрузка Parquet напрямую из Yandex Object Storage (S3)
-- Перед ручным выполнением замените плейсхолдеры <AWS_ACCESS_KEY_ID> и <AWS_SECRET_ACCESS_KEY>
-- (в notebooks/02_clickhouse_analytics.ipynb они подставляются автоматически из os.environ)
/*
INSERT INTO steam_analytics.steam_reviews
SELECT
    review_id,
    app_id,
    coalesce(app_name, '') AS app_name,
    coalesce(language, 'unknown') AS language,
    toDate(review_date) AS review_date,
    toUInt16(toYear(toDate(review_date))) AS year,
    toUInt8(coalesce(recommended, 0)) AS recommended,
    votes_helpful,
    toUInt8(label) AS label,
    toUInt8(coalesce(steam_purchase, 0)) AS steam_purchase,
    toUInt8(coalesce(received_for_free, 0)) AS received_for_free,
    toUInt8(coalesce(written_during_early_access, 0)) AS written_during_early_access,
    coalesce(author_playtime_at_review, 0.0) AS author_playtime_at_review,
    toUInt32(lengthUTF8(coalesce(review, ''))) AS review_len
FROM s3(
    'https://storage.yandexcloud.net/radaev-steam-ml-2026/processed/steam_reviews_parquet/year=*/*.parquet',
    '<AWS_ACCESS_KEY_ID>',
    '<AWS_SECRET_ACCESS_KEY>',
    'Parquet'
);
*/

-- 3. OLAP-запрос 1: Автоматический детектор ревью-бомбинга (Z-score по дневным негативным отзывам)
/*
WITH daily AS (
    SELECT
        app_id,
        any(app_name) AS app_name,
        review_date,
        count() AS daily_reviews,
        countIf(recommended = 0) AS neg_reviews,
        round(countIf(recommended = 0) / count(), 4) AS neg_share
    FROM steam_analytics.steam_reviews
    GROUP BY app_id, review_date
),
scored AS (
    SELECT
        app_id,
        app_name,
        review_date,
        daily_reviews,
        neg_reviews,
        neg_share,
        avg(neg_reviews) OVER (
            PARTITION BY app_id ORDER BY review_date
            RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS baseline_mean,
        stddevPop(neg_reviews) OVER (
            PARTITION BY app_id ORDER BY review_date
            RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS baseline_std,
        count() OVER (
            PARTITION BY app_id ORDER BY review_date
            RANGE BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS baseline_days
    FROM daily
)
SELECT
    app_id,
    app_name,
    review_date,
    daily_reviews,
    neg_reviews,
    neg_share,
    round((neg_reviews - baseline_mean) / nullIf(baseline_std, 0), 2) AS neg_z_score
FROM scored
WHERE baseline_days >= 7
  AND daily_reviews >= 30
  AND neg_share >= 0.50
  AND (neg_reviews - baseline_mean) / nullIf(baseline_std, 0) >= 3.0
ORDER BY neg_z_score DESC
LIMIT 25;
*/

-- 4. OLAP-запрос 2: Продуктовый срез — влияние часов в игре и факта покупки на полезность отзыва
/*
SELECT
    steam_purchase,
    written_during_early_access,
    multiIf(
        author_playtime_at_review < 60,   '1. < 1 ч',
        author_playtime_at_review < 600,  '2. 1-10 ч',
        author_playtime_at_review < 3000, '3. 10-50 ч',
        '4. 50+ ч'
    ) AS playtime_bucket,
    count() AS reviews_cnt,
    round(avg(label) * 100, 2) AS helpful_pct,
    round(avg(review_len), 1) AS avg_chars
FROM steam_analytics.steam_reviews
GROUP BY steam_purchase, written_during_early_access, playtime_bucket
ORDER BY steam_purchase DESC, written_during_early_access, playtime_bucket;
*/
