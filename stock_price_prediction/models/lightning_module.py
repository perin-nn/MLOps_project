"""PyTorch Lightning модуль для обучения модели."""

import pytorch_lightning as pl
import torch
import torch.nn as nn

from stock_price_prediction.models.lstm import LSTMModel


class StockPriceLightningModule(pl.LightningModule):
    """Lightning модуль для обучения LSTM."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
        learning_rate: float = 0.001,
        loss_fn: str = "mse",
    ):
        """Инициализация модуля."""
        super().__init__()
        self.save_hyperparameters()

        self.model = LSTMModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            output_size=output_size,
        )

        if loss_fn == "mse":
            self.criterion = nn.MSELoss()
        elif loss_fn == "mae":
            self.criterion = nn.L1Loss()
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")

        self.learning_rate = learning_rate

    def forward(self, x):
        """Прямой проход."""
        return self.model(x)

    def training_step(self, batch, batch_idx):
        """Шаг обучения."""
        x, y = batch
        y_pred = self(x)
        loss = self.criterion(y_pred, y)

        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True)

        mae = torch.mean(torch.abs(y_pred - y))
        self.log("train_mae", mae, on_step=False, on_epoch=True)

        return loss

    def validation_step(self, batch, batch_idx):
        """Шаг валидации."""
        x, y = batch
        y_pred = self(x)
        loss = self.criterion(y_pred, y)

        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True)

        mae = torch.mean(torch.abs(y_pred - y))
        self.log("val_mae", mae, on_step=False, on_epoch=True)

        return loss

    def test_step(self, batch, batch_idx):
        """Шаг тестирования."""
        x, y = batch
        y_pred = self(x)
        loss = self.criterion(y_pred, y)

        self.log("test_loss", loss, on_step=False, on_epoch=True)

        mae = torch.mean(torch.abs(y_pred - y))
        self.log("test_mae", mae, on_step=False, on_epoch=True)

        return loss

    def configure_optimizers(self):
        """Настройка оптимизатора."""
        optimizer = torch.optim.Adam(self.parameters(), lr=self.learning_rate)
        return optimizer
