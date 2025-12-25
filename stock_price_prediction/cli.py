"""Command-line interface для работы с моделью."""

import fire

from stock_price_prediction.data.download import download_stock_data
from stock_price_prediction.infer import infer
from stock_price_prediction.train import train


def main():
    """Точка входа CLI."""
    fire.Fire(
        {
            "download": download_stock_data,
            "train": train,
            "infer": infer,
        }
    )


if __name__ == "__main__":
    main()
