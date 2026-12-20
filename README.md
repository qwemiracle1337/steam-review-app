# Steam Cold-Start UGC Scoring & Review-Bombing Detection

| Параметр | Значение |
| :--- | :--- |
| **Автор** | Радаев Матвей |
| **Дисциплина** | Итоговый проект по Big Data |
| **Стек** | Apache Spark (PySpark), CatBoost, DuckDB, Yandex DataSphere, Yandex Object Storage (S3), ClickHouse (OLAP), Plotly |
| **Бакет S3** | `radaev-steam-ml-2026` |

> **Статус результатов:** код пайплайна, модули, схемы и тесты готовы к облачному прогону. Все фактические метрики, тайминги, размеры файлов и затраты ниже отмечены как `[ПОСЛЕ ПРОГОНА В DATASPHERE]` и будут заполнены строго по `reports/cloud/metrics.json` и `reports/cloud/tables/*.csv` после запуска в Yandex DataSphere.

---

## 1. Описание бизнес-задачи и данных

### Проблема и продуктовый контекст
Steam — крупнейшая цифровая витрина игр с десятками миллионов пользовательских отзывов (UGC). После релиза игры, крупного патча или распродажи за считанные часы публикуются тысячи новых отзывов. В момент публикации у каждого из них **`0` оценок от сообщества** (*cold-start*), при этом значительная часть ленты — однострочный спам, шутки или реплики игроков с несколькими минутами в игре.

Если сортировать свежие отзывы только по дате, аргументированные обзоры тонут в шуме, падает доверие к витрине и растут возвраты (refunds). Вторая проблема площадки и издателей — **ревью-бомбинг** (резкие скоординированные волны негатива из-за внешнего инфоповода или неудачного патча).

### Два контура решения
1. **ML-контур (Cold-Start UGC Scoring — для команды витрины и ранжирования):** предсказывает вероятность того, что сообщество признает новый отзыв полезным (`votes_helpful >= 1`), опираясь строго на сигналы, доступные в момент публикации (текст TF-IDF + структурные признаки текста + игровой опыт автора).
   - `PR-AUC` оценивает качество ранжирования полезных обзоров среди шумной массы;
   - `Precision@Top-K%` и `Lift` показывают, во сколько раз точнее модель наполняет блок «Свежие полезные» по сравнению со случайной сортировкой;
   - оптимальный порог на `Validation` балансирует чистоту выдачи (`Precision`) и охват (`Recall`).
2. **OLAP-контур (Spark SQL / ClickHouse — для аналитиков и комьюнити-менеджеров):** поверх всех очищенных отзывов строится дневная витрина тональности по играм и автоматический детектор ревью-бомбинга через 30-дневный скользящий **Z-score**.

### Характеристики данных
- **Источник:** Kaggle [`najzeko/steam-reviews-2021`](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021), файл `steam_reviews.csv`.
- **Объём:** ~21.7 млн строк, **8.17 ГБ**, 23 колонки.
- **Обоснование выбора Big Data-фреймворка:** объём сырого CSV (8.17 ГБ) и построение разреженных TF-IDF матриц на миллионах текстов выходят за комфортные рамки классического `pandas` в памяти одного процесса. **Apache Spark (`local[*]`)** обеспечивает потоковую обработку партициями, ленивые вычисления (DAG), колоночное сжатие Parquet, распределённый TF-IDF и `Spark ML Pipeline` с воспроизводимой сериализацией модели.

---

## 2. Архитектура и хранение данных

Вычисления выполняются на **одном узле Yandex DataSphere (`Apache Spark local[*]`)**, постоянное хранение слоёв данных и артефактов организовано в **Yandex Object Storage (S3)** (`radaev-steam-ml-2026`). Опциональный OLAP-слой поддерживается в **ClickHouse** (Managed ClickHouse в Yandex Cloud или локальный Docker `compose.yaml`) с прямой загрузкой Parquet через `s3(...)`.

![Архитектура решения](reports/cloud/figures/architecture.png)

### Слои хранения в Object Storage (`s3://radaev-steam-ml-2026/`)
| Слой | Назначение | Формат / оптимизация | Размер |
| :--- | :--- | :--- | ---: |
| `raw/` | Исходный файл `steam_reviews.csv` | CSV (без сжатия) | `[ПОСЛЕ ПРОГОНА]` |
| `processed/` | Очищенные отзывы (~21.7M → очищено) | Parquet + Snappy + `partitionBy("year")` | `[ПОСЛЕ ПРОГОНА]` |
| `marts/` | Дневная витрина тональности и Z-score | Parquet + Snappy | `[ПОСЛЕ ПРОГОНА]` |
| `models/` | Сериализованный лучший `PipelineModel` | Spark ML Parquet | `[ПОСЛЕ ПРОГОНА]` |
| `predictions/` | Сэмпл прогнозов на `test` (100k строк) | Parquet + Snappy | `[ПОСЛЕ ПРОГОНА]` |
| `reports/` | Таблицы, PNG-графики, `metrics.json`, `dashboard.html`, планы Spark | CSV / PNG / JSON / HTML / TXT | `[ПОСЛЕ ПРОГОНА]` |

![Схема ETL-пайплайна](reports/cloud/figures/etl.png)

---

## 3. Обработка данных в Apache Spark (6 обязательных практик)

1. **Явная схема (`StructType`):** 23 колонки в `scripts/schema.py`, переименование `author.*` → `author_*`.
2. **Очистка реальных аномалий:** фильтрация битых `votes_helpful` (`< 0` или `>= 1_000_000`, включая overflow ~4.398T), аномальных счётчиков автора (`>= 1_000_000`), пустых/сверхкоротких текстов (`<= 5` символов) и дат вне `2013–2021`.
3. **Изменение формата и сжатие:** CSV → Parquet (`compression="snappy"`), замер сжатия в МБ и кратности (`[ПОСЛЕ ПРОГОНА]`).
4. **Партиционирование:** `.partitionBy("year")` для ускорения временных фильтров (`partition pruning`).
5. **Кэширование:** `.persist(StorageLevel.MEMORY_AND_DISK)` на `train_ml` и `val_ml` с замером 1-го (холодного) и 2-го (кэшированного) проходов (`[ПОСЛЕ ПРОГОНА]`).
6. **Подтверждение DAG:** сохранение `explain(mode="formatted")` (`InMemoryTableScan`) и `rdd.toDebugString()` в `reports/cloud/spark/`.

---

## 4. Обучение моделей, защита от утечек и оценка

### Защита от Data Leakage
- Полностью исключены пост-публикационные и технические поля: `votes_funny`, `weighted_vote_score`, `comment_count`, `timestamp_updated`, `author_playtime_forever`, `author_playtime_last_two_weeks`, `author_last_played`, `author_steamid`, `row_idx`, `review_id`.
- Отсечены последние **30 дней** перед `max(timestamp_created)` (защита от *right-censoring*).
- Использовано честное временное разбиение: `train` (2018–2019), `val` (2020 H1), `test` (2020 H2).
- Отдельно сравнивается модель **с** и **без** snapshot-признаков `author_num_games_owned` / `author_num_reviews` (снятых на момент скрапинга 2021 года), чтобы честно оценить их вклад.

### Сравниваемые модели на Validation
1. `LR_baseline` — TF-IDF (`RegexTokenizer → StopWordsRemover → HashingTF → IDF`) + `StandardScaler(withMean=False)` + `LogisticRegression` (без балансировки).
2. `LR_undersampled` — даунсэмплинг мажоритарного класса строго на `train`.
3. `LR_weighted` — взвешивание классов (`weightCol="class_weight"`).
4. `LR_weighted_no_snapshot` — без snapshot-счётчиков автора.
5. `GBT_tabular` — `GBTClassifier` на табличных cold-start признаках.
6. `CatBoost_text_tabular` — градиентный бустинг `CatBoostClassifier` с нативной обработкой текста (`text_features=["review"]`) и `auto_class_weights="Balanced"`.

### Итоговые результаты на отложенном Test (2020 H2)
| Метрика | Значение |
| :--- | :--- |
| Модель-победитель | `[ПОСЛЕ ПРОГОНА]` |
| Оптимальный порог (по F1 на `val`) | `[ПОСЛЕ ПРОГОНА]` |
| `PR-AUC` (test) | `[ПОСЛЕ ПРОГОНА]` |
| `ROC-AUC` (test) | `[ПОСЛЕ ПРОГОНА]` |
| `Precision` / `Recall` / `F1` (test) | `[ПОСЛЕ ПРОГОНА]` |
| `Precision@Top-10%` / `Lift` | `[ПОСЛЕ ПРОГОНА]` |
| Воспроизводимость после reload (`max_abs_diff` на 1 000 строк) | `[ПОСЛЕ ПРОГОНА]` |

---

## 5. Структура репозитория

```text
steam-review-app/
├── docs/
│   └── run_cloud.md                   # Инструкция запуска в DataSphere, ClickHouse и DataLens
├── notebooks/
│   ├── 01_steam_pipeline_cloud.ipynb  # Основной облачный пайплайн (PySpark + S3 + Plotly)
│   └── 02_clickhouse_analytics.ipynb  # OLAP-аналитика в ClickHouse (Z-score и срезы)
├── scripts/
│   ├── schema.py                      # StructType, DuckDB/Spark ingest, очистка, витрина Z-score
│   ├── features.py                    # Cold-start признаки, балансировка, Spark ML Pipelines
│   ├── evaluation.py                  # PR/ROC-AUC, порог, Precision@K, сегменты, reload-check
│   ├── s3_utils.py                    # Загрузка/сводка слоёв Yandex Object Storage (boto3)
│   └── plotting.py                    # Схемы, PNG-графики и автономный Plotly HTML-дашборд
├── sql/
│   └── clickhouse_ddl.sql             # MergeTree DDL, s3(...) загрузка и OLAP-запросы
├── reports/cloud/figures/             # Схемы архитектуры/ETL и итоговые графики
├── compose.yaml                       # Локальный ClickHouse в Docker (опционально)
├── requirements.txt
├── .env.example
└── README.md
```

---

## 6. Затраты и остановка ресурсов
- **Общее время прогона в DataSphere:** `[ПОСЛЕ ПРОГОНА]`
- **Фактические затраты в Yandex Cloud:** `[ПОСЛЕ ПРОГОНА]`
- **Подтверждение остановки вычислений и удаления временных ресурсов:** `[СКРИНШОТ ПОСЛЕ ПРОГОНА]`
