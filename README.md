# Прогнозирование цен акций с использованием LSTM

Проект для прогнозирования будущих значений финансового временного ряда (цен акций) на основе исторических данных.

**GitHub**: https://github.com/perin-nn/MLOps_project

## Автор

**Преин Дмитрий**

## Описание

LSTM-модель для one-step-ahead предсказания цен акций. Модель работает с returns (относительными изменениями) для учета нестационарности данных.

- Вход: последовательность из 60 дней истории
- Выход: предсказание на следующий день
- Метрики: MSE, MAE
- Датасет: исторические данные с Yahoo Finance

## Setup

### Требования

- Python 3.13
- Git, UV

### Установка

```bash
git clone https://github.com/perin-nn/MLOps_project.git
cd MLOps_project

# Установка UV
curl -LsSf https://astral.sh/uv/install.sh | sh

# Виртуальное окружение
uv venv --python 3.13
source .venv/bin/activate

# Зависимости
uv pip sync requirements.txt
pip install -e . --no-deps

# Pre-commit хуки
pre-commit install
```

## Train

```bash
# Обучение
python -m stock_price_prediction.train

# С параметрами
python -m stock_price_prediction.train \
  data.ticker=AAPL \
  model.max_epochs=50

# MLflow UI
mlflow ui --port 8080
```

Результаты сохраняются в:
- `models/` - чекпоинты модели
- `plots/` - графики обучения
- MLflow - метрики и эксперименты

## Infer

```bash
python -m stock_price_prediction.infer \
  --model_path models/AAPL_final.ckpt \
  --scaler_path models/scaler.pkl \
  --data_path data/raw/AAPL.csv \
  --output_path predictions.csv
```

## Структура

```
MLOps_project/
├── stock_price_prediction/    # Основной пакет
│   ├── data/                   # Работа с данными
│   ├── models/                 # Модели
│   ├── train.py               # Обучение
│   └── infer.py               # Инференс
├── configs/                    # Hydra конфиги
├── tests/                      # Тесты
├── plots/                      # Графики
└── pyproject.toml             # Зависимости
```

## Разработка

```bash
# Code quality checks
pre-commit run --all-files
```

Инструменты: black, isort, flake8, prettier
