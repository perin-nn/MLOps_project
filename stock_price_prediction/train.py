"""Скрипт обучения модели предсказания цен акций."""

import subprocess
from pathlib import Path

import hydra
import matplotlib.pyplot as plt
import mlflow
import pytorch_lightning as pl
from omegaconf import DictConfig, OmegaConf
from pytorch_lightning.callbacks import EarlyStopping, ModelCheckpoint
from pytorch_lightning.loggers import MLFlowLogger
from torch.utils.data import DataLoader

from stock_price_prediction.data.dataset import StockPriceDataset, prepare_data
from stock_price_prediction.data.download import download_stock_data, load_data
from stock_price_prediction.models.lightning_module import StockPriceLightningModule


def get_git_commit_id() -> str:
    """Получение текущего git commit ID."""
    try:
        commit_id = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode("ascii").strip()
        return commit_id
    except Exception:
        return "unknown"


def pull_data_from_dvc():
    """Загрузка данных из DVC."""
    try:
        result = subprocess.run(
            ["dvc", "pull"],
            capture_output=True,
            text=True,
            check=False,
        )
    except Exception:
        pass


def save_training_plots(
    trainer: pl.Trainer, plots_dir: Path, model, test_dataset, scaler, last_prices
):
    """Сохранение графиков обучения."""
    import numpy as np
    import torch

    metrics = trainer.logger.experiment.get_run(trainer.logger.run_id).data.metrics
    client = mlflow.tracking.MlflowClient()

    # График 1: Кривые loss
    if "train_loss_epoch" in metrics and "val_loss" in metrics:
        plt.figure(figsize=(10, 6))

        train_loss = client.get_metric_history(trainer.logger.run_id, "train_loss_epoch")
        train_epochs = [m.step for m in train_loss]
        train_values = [m.value for m in train_loss]

        val_loss = client.get_metric_history(trainer.logger.run_id, "val_loss")
        val_epochs = [m.step for m in val_loss]
        val_values = [m.value for m in val_loss]

        plt.plot(train_epochs, train_values, marker="o", linewidth=2, label="Train Loss", alpha=0.8)
        plt.plot(
            val_epochs, val_values, marker="s", linewidth=2, label="Validation Loss", alpha=0.8
        )
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Loss (MSE)", fontsize=12)
        plt.title("Training and Validation Loss", fontsize=14, fontweight="bold")
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)

        plot_path = plots_dir / "loss_curves.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

    # График 2: Кривые MAE
    if "train_mae" in metrics and "val_mae" in metrics:
        plt.figure(figsize=(10, 6))

        train_mae = client.get_metric_history(trainer.logger.run_id, "train_mae")
        train_epochs = [m.step for m in train_mae]
        train_values = [m.value for m in train_mae]

        val_mae = client.get_metric_history(trainer.logger.run_id, "val_mae")
        val_epochs = [m.step for m in val_mae]
        val_values = [m.value for m in val_mae]

        plt.plot(train_epochs, train_values, marker="o", linewidth=2, label="Train MAE", alpha=0.8)
        plt.plot(
            val_epochs, val_values, marker="s", linewidth=2, label="Validation MAE", alpha=0.8
        )
        plt.xlabel("Epoch", fontsize=12)
        plt.ylabel("Mean Absolute Error", fontsize=12)
        plt.title("Training and Validation MAE", fontsize=14, fontweight="bold")
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)

        plot_path = plots_dir / "mae_curves.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close()

    # График 3: Предсказания vs реальные значения
    model.eval()

    num_samples = min(200, len(test_dataset))
    actuals = []
    predictions = []
    baselines = []

    with torch.no_grad():
        for i in range(num_samples):
            x, y = test_dataset[i]
            x = x.unsqueeze(0)

            pred = model(x)
            predictions.append(pred.item())
            actuals.append(y.item())

            # Naive baseline: последнее значение
            baseline = x[0, -1, 0].item()
            baselines.append(baseline)

    # Обратное преобразование returns в цены
    if last_prices is not None:
        train_size = int(len(last_prices) * 0.7)
        val_size = int(len(last_prices) * 0.15)
        test_start_idx = train_size + val_size

        actuals_orig = []
        predictions_orig = []
        baselines_orig = []

        for i in range(num_samples):
            idx = test_start_idx + i + 60

            if idx < len(last_prices):
                last_price = last_prices[idx - 1][0]

                actual_return = scaler.inverse_transform([[actuals[i]]])[0][0]
                pred_return = scaler.inverse_transform([[predictions[i]]])[0][0]
                baseline_return = scaler.inverse_transform([[baselines[i]]])[0][0]

                # price_t = price_{t-1} * (1 + return_t)
                actuals_orig.append(last_price * (1 + actual_return))
                predictions_orig.append(last_price * (1 + pred_return))
                baselines_orig.append(last_price * (1 + baseline_return))

        actuals_orig = np.array(actuals_orig)
        predictions_orig = np.array(predictions_orig)
        baselines_orig = np.array(baselines_orig)
    else:
        actuals_orig = scaler.inverse_transform(np.array(actuals).reshape(-1, 1)).flatten()
        predictions_orig = scaler.inverse_transform(np.array(predictions).reshape(-1, 1)).flatten()
        baselines_orig = scaler.inverse_transform(np.array(baselines).reshape(-1, 1)).flatten()

    plt.figure(figsize=(14, 7))
    time_steps = np.arange(num_samples)

    plt.plot(time_steps, actuals_orig, label="Actual", linewidth=2, alpha=0.8, color="#2E86AB")
    plt.plot(
        time_steps,
        predictions_orig,
        label="Model Prediction",
        linewidth=2,
        alpha=0.8,
        color="#F18F01",
        linestyle="--",
    )
    plt.plot(
        time_steps,
        baselines_orig,
        label="Baseline (Naive)",
        linewidth=1.5,
        alpha=0.6,
        color="#A23B72",
        linestyle=":",
    )

    plt.xlabel("Time Step", fontsize=12, fontweight="bold")
    plt.ylabel("Stock Price", fontsize=12, fontweight="bold")
    plt.title(
        "Stock Price Prediction: Actual vs Model vs Baseline", fontsize=14, fontweight="bold"
    )
    plt.legend(fontsize=11, loc="best")
    plt.grid(True, alpha=0.3)

    mae_model_orig = np.mean(np.abs(actuals_orig - predictions_orig))
    mae_baseline_orig = np.mean(np.abs(actuals_orig - baselines_orig))

    mae_model_norm = np.mean(np.abs(np.array(actuals) - np.array(predictions)))
    mae_baseline_norm = np.mean(np.abs(np.array(actuals) - np.array(baselines)))

    improvement = (mae_baseline_orig - mae_model_orig) / mae_baseline_orig * 100

    textstr = (
        f"Model MAE: ${mae_model_orig:.2f} (norm: {mae_model_norm:.4f})\n"
        f"Baseline MAE: ${mae_baseline_orig:.2f} (norm: {mae_baseline_norm:.4f})\n"
        f"Improvement: {improvement:.2f}%"
    )
    plt.text(
        0.02,
        0.98,
        textstr,
        transform=plt.gca().transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
    )

    plot_path = plots_dir / "predictions_vs_actual.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()


@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def train(cfg: DictConfig):
    """Обучение модели."""
    pl.seed_everything(cfg.seed)

    pull_data_from_dvc()

    # Создание папок
    data_dir = Path(cfg.paths.data_dir)
    models_dir = Path(cfg.paths.models_dir)
    plots_dir = Path(cfg.paths.plots_dir)

    data_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # Скачивание данных если нет
    data_file = data_dir / "raw" / f"{cfg.data.ticker}.csv"
    if not data_file.exists():
        download_stock_data(
            ticker=cfg.data.ticker,
            output_dir=str(data_dir / "raw"),
        )

    # Загрузка и подготовка данных
    df = load_data(str(data_file))

    train_data, val_data, test_data, scaler, last_prices = prepare_data(
        df,
        feature_col=cfg.data.feature_columns[0],
        train_ratio=cfg.data.train_ratio,
        val_ratio=cfg.data.val_ratio,
        test_ratio=cfg.data.test_ratio,
        normalize=cfg.data.normalize,
        use_returns=True,
    )

    # Создание датасетов
    train_dataset = StockPriceDataset(train_data, sequence_length=cfg.data.sequence_length)
    val_dataset = StockPriceDataset(val_data, sequence_length=cfg.data.sequence_length)
    test_dataset = StockPriceDataset(test_data, sequence_length=cfg.data.sequence_length)

    # Создание dataloaders
    train_loader = DataLoader(
        train_dataset, batch_size=cfg.model.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=cfg.model.batch_size, shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=cfg.model.batch_size, shuffle=False, num_workers=0
    )

    # Инициализация модели
    model = StockPriceLightningModule(
        input_size=cfg.model.input_size,
        hidden_size=cfg.model.hidden_size,
        num_layers=cfg.model.num_layers,
        dropout=cfg.model.dropout,
        output_size=cfg.model.output_size,
        learning_rate=cfg.model.learning_rate,
        loss_fn=cfg.model.loss_fn,
    )

    # MLflow настройка
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)

    mlf_logger = MLFlowLogger(
        experiment_name=cfg.mlflow.experiment_name,
        tracking_uri=cfg.mlflow.tracking_uri,
    )

    git_commit = get_git_commit_id()
    mlf_logger.log_hyperparams(
        {
            **OmegaConf.to_container(cfg.model, resolve=True),
            "git_commit": git_commit,
            "ticker": cfg.data.ticker,
            "sequence_length": cfg.data.sequence_length,
        }
    )

    # Callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=str(models_dir),
        filename=f"{cfg.data.ticker}-{{epoch:02d}}-{{val_loss:.4f}}",
        monitor="val_loss",
        mode="min",
        save_top_k=3,
    )

    early_stop_callback = EarlyStopping(
        monitor=cfg.model.early_stopping.monitor,
        patience=cfg.model.early_stopping.patience,
        mode=cfg.model.early_stopping.mode,
    )

    # Trainer
    trainer = pl.Trainer(
        max_epochs=cfg.model.max_epochs,
        callbacks=[checkpoint_callback, early_stop_callback],
        logger=mlf_logger,
        deterministic=True,
        log_every_n_steps=10,
    )

    # Обучение
    trainer.fit(model, train_loader, val_loader)

    # Тестирование
    trainer.test(model, test_loader)

    # Сохранение scaler
    import joblib

    scaler_path = models_dir / "scaler.pkl"
    joblib.dump(scaler, scaler_path)

    # Сохранение финальной модели
    final_model_path = models_dir / f"{cfg.data.ticker}_final.ckpt"
    trainer.save_checkpoint(final_model_path)

    # Сохранение графиков
    save_training_plots(trainer, plots_dir, model, test_dataset, scaler, last_prices)


if __name__ == "__main__":
    train()
