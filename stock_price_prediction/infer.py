"""Инференс для предсказания цен акций."""

import argparse
import subprocess

import joblib
import numpy as np
import pandas as pd
import torch

from stock_price_prediction.data.download import load_data
from stock_price_prediction.models.lightning_module import StockPriceLightningModule


def pull_data_from_dvc():
    """Загрузка данных из DVC."""
    try:
        subprocess.run(["dvc", "pull"], capture_output=True, text=True, check=False)
    except Exception:
        pass


def infer(
    model_path: str,
    scaler_path: str,
    data_path: str,
    sequence_length: int = 60,
    output_path: str = "predictions.csv",
):
    """Инференс на новых данных."""
    pull_data_from_dvc()

    model = StockPriceLightningModule.load_from_checkpoint(model_path)
    model.eval()

    scaler = joblib.load(scaler_path)

    df = load_data(data_path)

    # Подготовка данных
    data = df["Close"].values.reshape(-1, 1)
    data_normalized = scaler.transform(data)

    # Предсказания
    predictions = []
    actuals = []

    with torch.no_grad():
        for i in range(len(data_normalized) - sequence_length):
            sequence = data_normalized[i : i + sequence_length]
            x = torch.FloatTensor(sequence).unsqueeze(0)

            pred = model(x)
            predictions.append(pred.item())

            actuals.append(data_normalized[i + sequence_length].item())

    # Денормализация
    predictions = np.array(predictions).reshape(-1, 1)
    actuals = np.array(actuals).reshape(-1, 1)

    predictions_denorm = scaler.inverse_transform(predictions)
    actuals_denorm = scaler.inverse_transform(actuals)

    # Результаты
    results_df = pd.DataFrame(
        {
            "actual": actuals_denorm.flatten(),
            "predicted": predictions_denorm.flatten(),
            "error": actuals_denorm.flatten() - predictions_denorm.flatten(),
        }
    )

    # Метрики
    mse = np.mean((actuals_denorm - predictions_denorm) ** 2)
    mae = np.mean(np.abs(actuals_denorm - predictions_denorm))

    print(f"MSE: {mse:.4f}")
    print(f"MAE: {mae:.4f}")

    results_df.to_csv(output_path, index=False)


def main():
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="Инференс")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--scaler_path", type=str, required=True)
    parser.add_argument("--data_path", type=str, required=True)
    parser.add_argument("--sequence_length", type=int, default=60)
    parser.add_argument("--output_path", type=str, default="predictions.csv")

    args = parser.parse_args()

    infer(
        model_path=args.model_path,
        scaler_path=args.scaler_path,
        data_path=args.data_path,
        sequence_length=args.sequence_length,
        output_path=args.output_path,
    )


if __name__ == "__main__":
    main()
