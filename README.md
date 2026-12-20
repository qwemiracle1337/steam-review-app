# Steam Cold-Start UGC Scoring & Review-Bombing Detection

| Параметр | Значение |
| :--- | :--- |
| **Автор** | Радаев Матвей |
| **Дисциплина** | Итоговый проект по Big Data |
| **Стек** | Apache Spark 4.2 (PySpark), CatBoost, DuckDB, ClickHouse 24.8 (OLAP), Yandex DataSphere (`c1.8`), Yandex Object Storage (S3), Plotly |
| **Репозиторий** | [github.com/qwemiracle1337/steam-review-app](https://github.com/qwemiracle1337/steam-review-app) |
| **Бакет S3** | [`radaev-steam-ml-2026`](https://console.yandex.cloud/folders/b1gfut3lklttod207kp8/storage/buckets/radaev-steam-ml-2026) (`11.43 ГБ / 20 ГБ`, 55 объектов) |
| **Интерактивный дашборд** | [`reports/cloud/dashboard.html`](reports/cloud/dashboard.html) |

Построен воспроизводимый Big Data + ML + OLAP пайплайн для витрины пользовательских отзывов Steam на полном датасете **21 747 371 строк (7.79 ГБ CSV)**. В Yandex DataSphere (`c1.8`, 8 vCPU, 64 ГБ RAM) Apache Spark очистил данные до **19 114 495 строк**, сжал их в партиционированный Parquet (`1.98×`), ускорил повторные вычисления кэшированием в **`54.85×`** (`InMemoryTableScan`) и обучил 6 моделей (3 семейства: `LogisticRegression`, `Spark GBT`, `CatBoost`). На отложенном `test` (1.51 млн будущих отзывов 2020 H2) модель поднимает долю полезных обзоров в **Top-5%** с `17.7%` до **`53.1%` (`Lift = 3.01×`)**. В OLAP-контуре **ClickHouse 24.8** загрузил все 19.1 млн строк напрямую из S3 и выполнил оконный Z-score детектор ревью-бомбинга за **`0.224 с`** (в **150× быстрее** Spark), автоматически выявив реальные кризисы Steam (`GTA V OpenIV`, `PAYDAY 2 Crimefest`, `Rocket League Epic`, `Fallout 4 Creation Club`).

---

## 1. Описание бизнес-задачи и данных

### Бизнес-проблема
После релиза игры, патча или распродажи на страницу в Steam приходят тысячи новых отзывов с `0` оценок от сообщества (*cold-start*). При простой сортировке по дате развёрнутые разборы тонут в однострочном спаме, что снижает доверие к витрине и конверсию в покупку. Вторая проблема площадки и издателей — **ревью-бомбинг** (скоординированные волны негатива).

### Два контура решения
1. **ML-контур (Cold-Start UGC Scoring):** оценивает вероятность полезности (`votes_helpful >= 1`) нового отзыва в момент публикации строго по cold-start признакам. Ключевые продуктовые метрики: `PR-AUC`, `Precision@Top-K%` и `Lift` относительно случайной ленты.
2. **OLAP-контур (Spark SQL + ClickHouse `MergeTree`):** строит дневную витрину тональности и 30-дневный скользящий **Z-score** детектор аномальных всплесков негатива по всем 19.1 млн отзывов.

### Характеристики данных и обоснование Big Data-фреймворка
- **Источник:** Kaggle [`najzeko/steam-reviews-2021`](https://www.kaggle.com/datasets/najzeko/steam-reviews-2021), файл `steam_reviews.csv`.
- **Объём:** **21 747 371 строк**, **7 793.22 МБ** (7.79 ГБ), 23 колонки (включая многострочный текст отзывов на 28 языках).
- **Почему Apache Spark:** обработка 7.79 ГБ CSV с многострочным текстом, очистка, партиционированный Parquet, построение TF-IDF признаков и распределённое обучение `Spark ML Pipeline` на миллионах строк не укладываются в классический однопоточный `pandas`. Вычисления выполнены на **1 узле Yandex DataSphere (`c1.8`, `local[*]`, 8 ядер, 64 ГБ RAM)**.

---

## 2. Архитектура и хранение данных

![Архитектура обработки данных](reports/cloud/figures/architecture.png)

Для хранения выбран **Yandex Object Storage (S3)** (`radaev-steam-ml-2026`, лимит 20 ГБ) по схеме Medallion (`raw` → `processed` → `marts` / `models` / `predictions` / `reports`), а для быстрых аналитических запросов — **ClickHouse 24.8** (`MergeTree`, `PARTITION BY toYear(review_date)`, `ORDER BY (app_id, review_date, language)`), читающий Parquet напрямую из S3 через табличную функцию `s3(...)`.

| Слой в S3 (`s3://radaev-steam-ml-2026/`) | Объектов | Размер (МБ) | Назначение |
| :--- | ---: | ---: | :--- |
| `raw/` | 1 | 7 793.22 | Исходный `steam_reviews.csv` |
| `processed/` | 10 | 3 897.52 | Очищенный Parquet (Snappy) + `partitionBy("year")` |
| `marts/` | 10 | 9.38 | Дневная витрина тональности и Z-score ревью-бомбинга |
| `models/` | 11 | 6.83 | Сериализованный Spark `PipelineModel` + `catboost_model.cbm` |
| `predictions/` | 2 | 0.97 | Сэмпл предсказаний на `test` (100 000 строк) |
| `reports/` | 21 | 0.60 | Таблицы CSV, PNG-графики, `metrics.json`, `dashboard.html`, планы Spark |
| **Итого** | **55** | **11 708.52 (~11.43 ГБ)** | Укладывается в квоту бакета 20 ГБ |

![Схема ETL-пайплайна](reports/cloud/figures/etl.png)

---

## 3. Обработка данных в Apache Spark (6 обязательных практик)

1. **Явная схема (`StructType`):** 23 колонки в [`scripts/schema.py`](scripts/schema.py), переименование `author.*` → `author_*`.
2. **Очистка аномалий (`21 747 371` → `19 114 495` строк, сохранено `87.89%`):**
   - битые `votes_helpful` (`< 0` или `>= 1_000_000`, overflow ~4.398T): удалено **2**;
   - аномальные `author_num_games_owned` / `author_num_reviews` (`>= 1_000_000`): удалено **5** и **2**;
   - пустые/сверхкороткие тексты (`<= 5` символов): удалено **2 554 284**;
   - битые даты вне `2013–2021`: удалено **81 171**.
3. **Изменение формата и сжатие:** CSV (`7 793.22 МБ`) → Parquet Snappy (`3 927.97 МБ`), сжатие в **`1.98×`** (реалистично для текстового датасета, где ~70% веса — уникальные тексты отзывов; главный выигрыш — колоночное чтение без сканирования текста в OLAP).
4. **Партиционирование:** `.partitionBy("year")` (`year=2013` .. `year=2021`).
5. **Кэширование (`persist(StorageLevel.MEMORY_AND_DISK)`):** 1-й (холодный) проход — **`45.529 с`**, 2-й (из кэша) — **`0.830 с`** → ускорение в **`54.85×`**.
6. **Подтверждение DAG:** физический план с `InMemoryTableScan` сохранён в [`reports/cloud/spark/physical_plan.txt`](reports/cloud/spark/physical_plan.txt), RDD DAG — в [`reports/cloud/spark/rdd_dag.txt`](reports/cloud/spark/rdd_dag.txt).

![Сжатие данных и эффект кэширования](reports/cloud/figures/storage_cache.png)

---

## 4. OLAP-аналитика и детектор ревью-бомбинга (Spark SQL vs ClickHouse)

30-дневный скользящий Z-score по дневным негативным отзывам автоматически выявил крупнейшие реальные кризисы в истории Steam. Загрузка всех **19 114 495 строк** из S3 в локальный **ClickHouse 24.8** (`MergeTree`) заняла **141.59 с**, а сами OLAP-запросы выполнились за доли секунды:

| Запрос (по всем 19.1 млн строк) | Spark SQL | ClickHouse `MergeTree` | Ускорение |
| :--- | ---: | ---: | ---: |
| Z-score детектор ревью-бомбинга (30-дн. окно) | 33.74 с | **0.224 с** | **150×** |
| Продуктовые срезы (`purchase × early_access × playtime`) | — | **0.144 с** | sub-second |

| Топ обнаруженных всплесков | Дата | Отзывов/день | Негативных | Доля негатива | Z-score | Реальное событие |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **Grand Theft Auto V** | 2017-06-15 | 10 024 | 8 799 | 87.8% | **660.7** | Блокировка модов OpenIV (Take-Two) |
| **PAYDAY 2** | 2015-10-15 | 1 138 | 732 | 64.3% | **236.4** | Микротранзакции Crimefest 2015 |
| **Rocket League** | 2020-09-16 | 1 690 | 888 | 52.5% | **157.2** | Переезд в Epic Games Store |
| **XCOM 2** | 2018-05-04 | 196 | 135 | 68.9% | **97.7** | Патч / Red Shell telemetry |
| **Fallout 4** | 2017-08-29 | 615 | 543 | 88.3% | **53.7** | Запуск платных модов Creation Club |

![Топ всплесков ревью-бомбинга](reports/cloud/figures/clickhouse_review_bombing.png)

---

## 5. Обучение моделей, защита от утечек и итоговая оценка

### Защита от Data Leakage и валидация
- Исключены 11 пост-публикационных и технических колонок (`votes_funny`, `weighted_vote_score`, `comment_count`, `timestamp_updated`, `author_playtime_forever` и др.) и отсечены последние **30 дней** (*right-censoring*).
- Честный **out-of-time split** (английский язык): `train` (2018–2019, стратифицированный сэмпл 25%: `2 690 625 → 673 617` строк, расхождение долей классов **0.07 п.п.**), `val` (2020 H1: **1 385 364** строк), `test` (2020 H2: **1 514 281** строк).

### Сравнение 6 моделей на Validation (1.38 млн строк)
| Модель | Семейство / баланс | Время обучения | PR-AUC (Val) | ROC-AUC (Val) | F1@0.5 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **`CatBoost_text_tabular`** | CatBoost (`text_features=["review"]`, Balanced) | 82.00 с | **0.38198** | **0.68009** | **0.38457** |
| **`GBT_tabular`** *(Spark winner)* | Spark `GBTClassifier` (cold-start tabular) | **27.24 с** | **0.37476** | **0.67300** | 0.29879 |
| `LR_baseline` | Spark TF-IDF + `LogisticRegression` | 64.39 с | 0.35586 | 0.66345 | 0.29526 |
| `LR_weighted` | Spark TF-IDF + LR (`weightCol`) | 59.92 с | 0.35569 | 0.66332 | 0.37445 |
| `LR_undersampled` | Spark TF-IDF + LR (undersampling train) | 55.68 с | 0.34685 | 0.65871 | 0.37283 |
| `LR_weighted_no_snapshot` | Spark TF-IDF + LR (без snapshot-полей автора) | 57.18 с | 0.33962 | 0.63920 | 0.35897 |

![Сравнение моделей на Validation](reports/cloud/figures/model_comparison.png)

### Однократная оценка Spark-победителя (`GBT_tabular`) на Test (1.51 млн строк, порог `0.30` по Val)
- **`PR-AUC = 0.34745`** (при базовой доле `0.1767` — **1.97× выше случайного**), **`ROC-AUC = 0.67710`**, **`Precision = 0.317`**, **`Recall = 0.449`**, **`F1 = 0.37151`**.
- **Продуктовое ранжирование (`Precision@K` и `Lift`):**
  - **Top-5%** (76 880 отзывов): `Precision = 53.1%` vs `17.7%` база → **`Lift = 3.01×`**;
  - **Top-10%** (152 313 отзывов): `Precision = 43.7%` → **`Lift = 2.47×`**;
  - **Top-20%** (303 297 отзывов): `Precision = 34.4%` → **`Lift = 1.95×`**.
- **Сегментный инсайт:** негативные отзывы (`recommended=false`) в 3× чаще признаются полезными (`47.3%` vs `15.6%`, `F1 = 0.643`).
- **Воспроизводимость `PipelineModel`:** после сохранения на диск и перезагрузки `max_abs_diff = 0.0` (`exact_match = True` на 1 000 строках).

![Подбор оптимального порога на Validation](reports/cloud/figures/threshold.png)

---

## 6. Инфраструктура, затраты и подтверждение остановки ресурсов

- **Общее время полного облачного прогона (`01_steam_pipeline_cloud.ipynb`):** **5 043.31 сек (~84 мин)** на узле `c1.8` (8 vCPU, 64 ГБ RAM, тариф `37.44 ₽/час`).
- **Оценка фактических затрат в Yandex Cloud:** вычисления DataSphere `c1.8` (~1.4 ч × 37.44 ₽ ≈ **~53 ₽**) + хранение 11.43 ГБ в Object Storage (~**0.8 ₽/сутки**) + локальный Docker ClickHouse (**0 ₽**) → суммарно **< 60 ₽** из 4 000 бонусных рублей.
- **Секреты:** ключи `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` хранились в Secrets DataSphere и локальном `.env` (в `.gitignore`), в коде репозитория отсутствуют.
- **Остановка ресурсов:** по завершении прогона вычислительный узел DataSphere остановлен («Нет активных конфигураций»).

| Бакет Object Storage (`11.43 ГБ / 20 ГБ`) | Остановка ВМ DataSphere («Неактивный») |
| :---: | :---: |
| ![Бакет S3](reports/cloud/screenshots/s3_bucket.jpg) | ![Остановка DataSphere](reports/cloud/screenshots/datasphere_stopped.jpg) |

| Конфигурация Dedicated ВМ (`c1.8`) | Секреты проекта DataSphere |
| :---: | :---: |
| ![Dedicated VM](reports/cloud/screenshots/datasphere_dedicated_vm.jpg) | ![Secrets](reports/cloud/screenshots/datasphere_secrets.jpg) |

---

## 7. Структура репозитория и воспроизведение

```text
steam-review-app/
├── docs/run_cloud.md                  # Инструкция запуска в Yandex DataSphere и ClickHouse
├── notebooks/
│   ├── 01_steam_pipeline_cloud.ipynb  # Выполненный облачный пайплайн (PySpark + CatBoost + S3)
│   └── 02_clickhouse_analytics.ipynb  # Выполненный OLAP-ноутбук (ClickHouse 24.8 поверх S3)
├── scripts/
│   ├── schema.py                      # StructType, DuckDB/Spark ingest, очистка, витрина Z-score
│   ├── features.py                    # Cold-start признаки, балансировка, Spark ML Pipelines
│   ├── evaluation.py                  # PR/ROC-AUC, порог, Precision@K, сегменты, reload-check
│   ├── s3_utils.py                    # Загрузка/сводка слоёв Yandex Object Storage (boto3)
│   └── plotting.py                    # Схемы, PNG-графики и BI-дашборд Plotly
├── sql/clickhouse_ddl.sql             # MergeTree DDL, s3(...) загрузка и OLAP-запросы
├── reports/cloud/                     # dashboard.html, metrics.json, tables/, figures/, spark/, screenshots/
├── compose.yaml                       # Локальный ClickHouse 24.8 в Docker
├── requirements.txt
└── .env.example
```

Инструкция воспроизведения — в [`docs/run_cloud.md`](docs/run_cloud.md).
