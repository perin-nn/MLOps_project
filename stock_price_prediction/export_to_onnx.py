"""Экспорт модели в ONNX формат."""

import argparse
from pathlib import Path

import torch

from stock_price_prediction.models.lightning_module import StockPriceLightningModule


def export_to_onnx(
    checkpoint_path: str,
    output_path: str,
    sequence_length: int = 60,
    input_size: int = 1,
):
    """
    Экспорт модели в ONNX.

    Args:
        checkpoint_path: Путь к чекпоинту модели
        output_path: Путь для сохранения ONNX модели
        sequence_length: Длина входной последовательности
        input_size: Количество входных признаков
    """
    model = StockPriceLightningModule.load_from_checkpoint(checkpoint_path)
    model.eval()

    dummy_input = torch.randn(1, sequence_length, input_size)

    torch.onnx.export(
        model.model,
        dummy_input,
        output_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    print(f"Модель экспортирована в {output_path}")

    try:
        import onnx

        onnx_model = onnx.load(output_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX модель валидна")
    except ImportError:
        pass


def main():
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="Экспорт модели в ONNX")
    parser.add_argument(
        "--checkpoint-path",
        type=str,
        required=True,
        help="Путь к чекпоинту модели",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="models/model.onnx",
        help="Путь для сохранения ONNX модели",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=60,
        help="Длина входной последовательности",
    )
    parser.add_argument(
        "--input-size",
        type=int,
        default=1,
        help="Количество входных признаков",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    export_to_onnx(
        checkpoint_path=args.checkpoint_path,
        output_path=args.output_path,
        sequence_length=args.sequence_length,
        input_size=args.input_size,
    )


if __name__ == "__main__":
    main()
