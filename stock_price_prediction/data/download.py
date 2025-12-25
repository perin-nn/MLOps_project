"""Module for downloading stock market data."""

from pathlib import Path

import pandas as pd


def download_stock_data(
    ticker: str = "AAPL",
    output_dir: str = "data/raw",
    start_date: str = "2010-01-01",
    end_date: str = "2023-12-31",
) -> Path:
    """
    Скачивание данных по акциям с Yahoo Finance.

    Args:
        ticker: Тикер акции (AAPL, TSLA, MSFT и т.д.)
        output_dir: Директория для сохранения
        start_date: Начальная дата (YYYY-MM-DD)
        end_date: Конечная дата (YYYY-MM-DD)

    Returns:
        Путь к скачанному CSV файлу
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    output_file = output_path / f"{ticker}.csv"

    # Используем Yahoo Finance API через библиотеку yfinance
    import yfinance as yf

    print(f"Downloading {ticker} stock data...")
    stock = yf.Ticker(ticker)
    # Скачиваем исторические данные за период
    df = stock.history(start=start_date, end=end_date)

    # Сохраняем в CSV файл
    df.to_csv(output_file)
    print(f"Data saved to {output_file}")
    print(f"Downloaded {len(df)} rows")

    return output_file


def load_data(data_path: str) -> pd.DataFrame:
    """
    Load stock data from CSV file.

    Args:
        data_path: Path to the CSV file

    Returns:
        DataFrame with stock data
    """
    df = pd.read_csv(data_path, index_col=0, parse_dates=True)
    return df


if __name__ == "__main__":
    import fire

    fire.Fire(download_stock_data)
