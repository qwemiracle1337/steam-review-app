# Воспроизведение пайплайна

## 1. Переменные окружения и секреты

Пайплайн читает учётные данные Object Storage исключительно из переменных окружения (в Yandex DataSphere — из раздела **Secrets**, локально — из файла `.env` по шаблону `.env.example`):

- `AWS_ACCESS_KEY_ID` — идентификатор статического ключа доступа S3;
- `AWS_SECRET_ACCESS_KEY` — секретная часть ключа S3;
- `S3_BUCKET` — имя бакета (по умолчанию `radaev-steam-ml-2026`).

## 2. Запуск облачного ETL + ML пайплайна (Yandex DataSphere)

1. Клонировать репозиторий в рабочее пространство DataSphere:
   ```bash
   git clone https://github.com/qwemiracle1337/steam-review-app.git
   cd steam-review-app
   ```
2. Выбрать вычислительную конфигурацию не ниже `c1.4` / `c1.8` (от 16–64 ГБ RAM, Apache Spark работает в режиме `local[*]`).
3. Установить зависимости из `requirements.txt` (при отсутствии JRE 17 в образе задать `JAVA_HOME`).
4. Выполнить ноутбук `notebooks/01_steam_pipeline_cloud.ipynb` сверху вниз.
5. Артефакты сохраняются локально в `reports/cloud/` и выгружаются в Yandex Object Storage (`raw/`, `processed/`, `marts/`, `models/`, `predictions/`, `reports/`). После завершения вычислений остановить узел DataSphere.

## 3. Запуск OLAP-контура в ClickHouse (Docker)

1. Поднять локальный контейнер ClickHouse 24.8:
   ```bash
   docker compose up -d
   ```
2. Создать файл `.env` с ключами `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY` для чтения Parquet из S3.
3. Выполнить ноутбук `notebooks/02_clickhouse_analytics.ipynb`: ClickHouse создаёт таблицу `steam_analytics.steam_reviews` (`MergeTree`, `PARTITION BY toYear(review_date)`), загружает очищенный Parquet напрямую из S3 через `s3(...)` и выполняет аналитические запросы (Z-score детектор ревью-бомбинга и продуктовые срезы).
4. После завершения работы остановить контейнер:
   ```bash
   docker compose down
   ```
