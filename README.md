# Курсовой проект по предмету ML/DLOps
---
Подготовил: Панфилов Михаил Алексеевич

## Задача

Регрессия: предсказать цену за ночь (price) объявления Airbnb в Лондоне
по координатам, вместимости, числу комнат и кроватей, району и типу жилья

Модель: KNeighborsRegressor (5 соседей) внутри sklearn Pipeline. Метрики: MAE, RMSE, R2

## Структура проекта

    01_read_data.ipynb    чтение CSV из S3
    02_training.ipynb     разведка разбиение выбор модели оценка на test
    03_pipeline.ipynb     итоговый Pipeline сохранение и загрузка model.pkl
    train/                скрипт обучения и Dockerfile сервис train
    api/                  FastAPI-приложение и Dockerfile сервис api
    compose.yaml          оба сервиса и общий том model-data
    request.json          пример запроса к API
    .env.example          шаблон переменных окружения для Docker

## Окружение

В проекте используется менеджер пакетов uv. 
Команды инициализации окружения и регистрация ядра для jupyter:
```bash
    uv venv --python 3.11
    source .venv/bin/activate
    uv pip install -r requirements.txt
    python -m ipykernel install --user --name mlops26
```

## Данные

Источник: Inside Airbnb Лондон, три снимка 2026 года: март, июнь, сентябрь
Файл: s3://mlops26-course-bucket/prepared/listings.csv
Хранилище: Yandex Object Storage, endpoint https://storage.yandexcloud.net, регион ru-central1.

Деление: март train, июнь validation, сентябрь test - без дублирования

## Ключи доступа

1. Создайть в корне репозитория файл secretkeys.py с двумя переменными
    
    ```python
    KEY_ID = "..."
    ACCESS_KEY = "..."
    ```
Файл указан в .gitignore

## Локальная копия данных

Запасная копия того же CSV должна лежать в data/listings.csv
Скачать ее можно в ноутбуке, если добавить временную ячейку после ячейки с настройками:

    LOCAL_PATH.parent.mkdir(exist_ok=True)
    s3.download_file(S3_BUCKET, S3_KEY, str(LOCAL_PATH))

## Запуск

```bash
    source .venv/bin/activate
    jupyter lab
```

## Ноутбуки

1. 01_read_data.ipynb: чтение CSV из S3
2. 02_training.ipynb: регрессия цены, разбиение по снимкам, выбираем между Ridge, соседями и деревом по MAE на validation, финальная оценка на test
3. 03_pipeline.ipynb: итоговый Pipeline (ColumnTransformer + KNN), сохранение в artifacts/model.pkl. Файл model.pkl в git не храним
4. 04_mlflow.ipynb: эксперименты с MLflow, сравнение числа соседей
5. 05_statistics.ipynb:    статистическое сравнение Ridge и соседей

## Обучение в Docker

1. `cp .env.example .env` - заполняем переменные окружения.

   Нужные переменные: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_DEFAULT_REGION,
   S3_ENDPOINT_URL, S3_BUCKET, S3_KEY. 

   Файл .env в git не попадает.
   для запуска на другом файле с тем же форматом поменяйте S3_KEY в .env

2. `docker compose up --build` - запустить Docker Desktop и обучение.

   Сервис train читает данные из S3, обучает Pipeline и выводит метрики.

`docker compose run --rm train ls -la /artifacts - посмотреть содержимое тома.

## API в Docker

    1. `docker compose up --build` - поднять оба контейнера, сервис train обучает pipeline, сохраняет model.pkl, а затем стартует сервис api, который отдает предсказания.

Пример запроса из корня репозитория:

    curl http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      --data-binary @request.json

ответ: {"price":155.22,"model_version":"airbnb-knn-1"}

проверка сервиса: http://localhost:8000/health
документация: http://localhost:8000/docs

## MLflow

`04_mlflow.ipynb` - три запуска KNN с n_neighbors 5, 10 и 20. В каждом запуске логируются n_neighbors, метрики на validation и test и весь Pipeline как артефакт. Ключи S3 ноутбук теперь берет из .env через python-dotenv, как и Docker.

Хранилище локальное: mlflow.db и папка mlruns рядом с ноутбуком, в git их нет.
Просмотр в браузере по желанию:

    mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

## Тесты

Тесты лежат в папке tests
маленький набор данных собран в tests/conftest.py, клиент S3 подменяется

    uv pip install -r requirements-dev.txt
    python -m pytest -v

- test_data.py: чтение CSV из S3
- test_pipeline.py: заполнение пропусков и число предсказаний
- test_artifact.py: прогнозы совпадают
- test_api.py: POST /predict через FastAPI TestClient

## CI

GitHub Actions запускает тесты на каждый push или pull request

Внутри .github/workflows/tests.yml ставит Python 3.11, зависимости из requirements-dev.txt и выполняет `python -m pytest -q`

## Streamlit

В приложении сравниваем прогнозы модели на базовой (июнь) и новой (сентябрь) выборках
Показывает число объектов, средний и медианный прогноз, статистики,
распределение прогнозов и средний прогноз по типу жилья.

Готовые CSV лежат в predictions/

    streamlit run app.py

Свои CSV можно загрузить в боковой панели (столбец prediction)

Пересоздать CSV из S3 (нужен .env с ключами):

    python make_predictions.py

## Дополнительное задание: статистика

05_statistics.ipynb сравнивает Ridge и соседей (k=5) на сентябре
Парный bootstrap по объявлениям - 10 000 выборок

| | MAE | 95% интервал |
|---|---|---|
| Ridge | 111.42 | 102.37 - 122.67 |
| Соседи | 102.51 | 93.98 - 112.47 |
| Разница | 8.91 | 4.56 - 13.20 |

p-value < 0.0001 - рекомендуем KNN, поскольку значимо точнее Ridge