# Инструкция запуска в Yandex DataSphere и подключения дашборда

## 1. Подготовка секретов в Yandex DataSphere
1. Откройте проект **«Радаев_Матвей_Итоговый_проект_BigData»** в облаке `urfu-ml-automation-2026`.
2. Убедитесь, что в разделе **Secrets** проекта добавлены секреты:
   - `AWS_ACCESS_KEY_ID` — статический ключ доступа сервисного аккаунта к бакету `radaev-steam-ml-2026`;
   - `AWS_SECRET_ACCESS_KEY` — секретная часть статического ключа.
3. При необходимости задайте `S3_BUCKET=radaev-steam-ml-2026` (установлен значением по умолчанию).

## 2. Запуск основного пайплайна (PySpark + S3)
1. В терминале DataSphere клонируйте репозиторий:
   ```bash
   git clone <URL_вашего_репозитория>
   cd steam-review-app
   ```
2. Выберите вычислительный узел DataSphere (рекомендуется `c1.4` / `c1.8`, от 16 ГБ RAM, чтобы `spark.driver.memory=12g` работал с запасом).
3. Откройте `notebooks/01_steam_pipeline_cloud.ipynb`, при необходимости раскомментируйте `%pip install ...` в первой ячейке и выполните **Run All**.
4. После выполнения проверьте сгенерированные артефакты:
   - локально в `reports/cloud/` (`metrics.json`, `dashboard.html`, `figures/*.png`, `tables/*.csv`, `spark/physical_plan.txt`, `spark/rdd_dag.txt`);
   - в бакете S3 `radaev-steam-ml-2026` (слои `raw/`, `processed/`, `marts/`, `models/`, `predictions/`, `reports/`).

## 3. Опционально: OLAP в ClickHouse (Yandex Cloud или локальный Docker)
- **Локально бесплатно (Docker):**
  ```bash
  docker compose up -d
  ```
  Затем откройте `notebooks/02_clickhouse_analytics.ipynb` и выполните все ячейки (ClickHouse прочитает Parquet напрямую из S3 через `s3(...)`).
- **В Yandex Managed ClickHouse:** укажите `CH_HOST`, `CH_PORT=8443`, `CH_USER`, `CH_PASSWORD`, `CH_SECURE=true` в секретах/переменных окружения и выполните `notebooks/02_clickhouse_analytics.ipynb`.

## 4. Опционально: дашборд в Yandex DataLens
1. Откройте **Yandex DataLens** в том же каталоге Yandex Cloud.
2. Создайте подключение:
   - либо к **ClickHouse** (таблица `steam_analytics.steam_reviews`),
   - либо загрузите итоговые витрины из `reports/cloud/tables/` (`review_bombing_top.csv`, `segment_metrics.csv`, `model_comparison.csv`).
3. Соберите чарты (барчарт Z-score ревью-бомбинга, сравнение моделей, сегменты) на один дашборд и сделайте скриншот для отчёта.

## 5. Завершение работы и фиксация удаления ресурсов (обязательно для ТЗ!)
1. Сделайте скриншоты:
   - структуры каталога и ресурсов в Yandex Cloud;
   - содержимого бакета `radaev-steam-ml-2026`;
   - **остановки вычислений в Yandex DataSphere** (и удаления кластера ClickHouse, если он создавался);
   - вкладки **Биллинг / Детализация затрат** за время прогона.
2. Перенесите папку `reports/cloud/` и скриншоты в репозиторий GitHub, после чего заполните `[ПОСЛЕ ПРОГОНА]` в `README.md`, отчёт Word/PDF и презентацию.
