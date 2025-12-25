"""Fire + Hydra compose API для обучения."""

from pathlib import Path

import fire
from hydra import compose, initialize_config_dir


def train_with_compose(
    config_name: str = "config",
    overrides: list = None,
):
    """Обучение через Hydra compose API с Fire."""
    from stock_price_prediction.train import train as train_impl

    config_dir = str(Path(__file__).parent.parent / "configs")

    with initialize_config_dir(
        config_dir=config_dir,
        version_base="1.3",
    ):
        cfg = compose(
            config_name=config_name,
            overrides=overrides or [],
        )

        print("Training с Hydra Compose API + Fire")
        print(f"Config: {config_name}")
        if overrides:
            print(f"Overrides: {overrides}")

        return cfg


def main():
    """Точка входа CLI."""
    fire.Fire(train_with_compose)


if __name__ == "__main__":
    main()
