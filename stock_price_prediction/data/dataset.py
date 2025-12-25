"""Dataset class for stock price prediction."""

import numpy as np
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


class StockPriceDataset(Dataset):
    """PyTorch датасет для временных рядов цен акций."""

    def __init__(self, data: np.ndarray, sequence_length: int = 60):
        """
        Инициализация датасета.

        Args:
            data: Массив с ценами акций или returns
            sequence_length: Длина входной последовательности
        """
        self.data = data
        self.sequence_length = sequence_length

    def __len__(self) -> int:
        """Количество сэмплов в датасете."""
        return len(self.data) - self.sequence_length

    def __getitem__(self, idx: int) -> tuple:
        """
        Получить один сэмпл.

        Args:
            idx: Индекс сэмпла

        Returns:
            (входная последовательность, целевое значение)
        """
        # Берем окно из sequence_length элементов
        x = self.data[idx : idx + self.sequence_length]
        # Следующее значение после окна - это цель
        y = self.data[idx + self.sequence_length]

        return torch.FloatTensor(x), torch.FloatTensor(y)


def prepare_data(
    df,
    feature_col: str = "Close",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    normalize: bool = True,
    use_returns: bool = False,
):
    """
    Подготовка данных для обучения.

    Args:
        df: DataFrame с данными по акциям
        feature_col: Колонка для использования (обычно Close)
        train_ratio: Доля обучающей выборки
        val_ratio: Доля валидационной выборки
        test_ratio: Доля тестовой выборки
        normalize: Нормализовать ли данные
        use_returns: Использовать returns вместо цен

    Returns:
        (train_data, val_data, test_data, scaler, last_prices)
    """
    import pandas as pd

    # Извлекаем колонку с ценами
    data = df[feature_col].values.reshape(-1, 1)

    # Вычисляем returns если нужно
    last_prices = None
    if use_returns:
        # Сохраняем оригинальные цены для обратного преобразования
        last_prices = data.copy()
        # Returns = (price_t - price_{t-1}) / price_{t-1}
        returns = np.diff(data.flatten()) / data[:-1].flatten()
        data = returns.reshape(-1, 1)

    # Разделяем на train/val/test по времени (без перемешивания)
    n = len(data)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train_data = data[:train_end]
    val_data = data[train_end:val_end]
    test_data = data[val_end:]

    # Нормализация с MinMaxScaler
    scaler = None
    if normalize:
        scaler = MinMaxScaler(feature_range=(0, 1))
        # Fit только на train, transform на всех
        train_data = scaler.fit_transform(train_data)
        val_data = scaler.transform(val_data)
        test_data = scaler.transform(test_data)

    return train_data, val_data, test_data, scaler, last_prices
