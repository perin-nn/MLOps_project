"""LSTM model for stock price prediction."""

import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    """LSTM модель для предсказания временных рядов."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        """
        Инициализация LSTM модели.

        Args:
            input_size: Количество входных признаков (1 для цены)
            hidden_size: Размер скрытого слоя
            num_layers: Количество слоев LSTM
            dropout: Dropout для регуляризации
            output_size: Размер выхода (1 для одной точки)
        """
        super(LSTMModel, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM слои с dropout между ними
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
        )

        # Fully connected слой для финального предсказания
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        """
        Прямой проход через сеть.

        Args:
            x: Входной тензор (batch_size, seq_len, input_size)

        Returns:
            Предсказание (batch_size, output_size)
        """
        # Инициализация hidden и cell states
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(x.device)

        # Forward propagation через LSTM
        out, _ = self.lstm(x, (h0, c0))

        # Берем выход последнего временного шага
        out = self.fc(out[:, -1, :])

        return out
