"""Конвертация ONNX модели в TensorRT engine."""

import argparse
from pathlib import Path


def convert_onnx_to_tensorrt(
    onnx_path: str,
    output_path: str,
    precision: str = "fp16",
    max_batch_size: int = 32,
    workspace_size: int = 1024,
):
    """
    Конвертация ONNX в TensorRT.

    Args:
        onnx_path: Путь к ONNX модели
        output_path: Путь для сохранения TensorRT engine
        precision: Точность ('fp32', 'fp16', 'int8')
        max_batch_size: Максимальный размер батча
        workspace_size: Размер workspace в MB
    """
    try:
        import tensorrt as trt
    except ImportError:
        print("TensorRT не установлен")
        print("Установка:")
        print("1. Скачать: https://developer.nvidia.com/tensorrt")
        print("2. pip install tensorrt")
        return False

    TRT_LOGGER = trt.Logger(trt.Logger.WARNING)

    print(f"ONNX: {onnx_path}")
    print(f"Output: {output_path}")
    print(f"Precision: {precision}")

    builder = trt.Builder(TRT_LOGGER)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, TRT_LOGGER)

    with open(onnx_path, "rb") as model:
        if not parser.parse(model.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return False

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_size * (1024 * 1024))

    if precision == "fp16":
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "int8":
        if builder.platform_has_fast_int8:
            config.set_flag(trt.BuilderFlag.INT8)

    profile = builder.create_optimization_profile()
    input_tensor = network.get_input(0)
    input_shape = input_tensor.shape

    profile.set_shape(
        input_tensor.name,
        (1, input_shape[1], input_shape[2]),
        (max_batch_size // 2, input_shape[1], input_shape[2]),
        (max_batch_size, input_shape[1], input_shape[2]),
    )
    config.add_optimization_profile(profile)

    serialized_engine = builder.build_serialized_network(network, config)

    if serialized_engine is None:
        print("Ошибка сериализации")
        return False

    with open(output_path, "wb") as f:
        f.write(serialized_engine)

    print(f"TensorRT engine сохранен в {output_path}")
    return True


def main():
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="Конвертация ONNX в TensorRT")
    parser.add_argument(
        "--onnx-path",
        type=str,
        default="models/model.onnx",
        help="Путь к ONNX модели",
    )
    parser.add_argument(
        "--output-path",
        type=str,
        default="models/model.trt",
        help="Путь для TensorRT engine",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="fp16",
        choices=["fp32", "fp16", "int8"],
        help="Точность",
    )
    parser.add_argument(
        "--max-batch-size",
        type=int,
        default=32,
        help="Максимальный размер батча",
    )
    parser.add_argument(
        "--workspace-size",
        type=int,
        default=1024,
        help="Размер workspace в MB",
    )

    args = parser.parse_args()

    output_dir = Path(args.output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)

    success = convert_onnx_to_tensorrt(
        onnx_path=args.onnx_path,
        output_path=args.output_path,
        precision=args.precision,
        max_batch_size=args.max_batch_size,
        workspace_size=args.workspace_size,
    )

    if success:
        print("Конвертация успешна")
    else:
        print("Конвертация не удалась")
        exit(1)


if __name__ == "__main__":
    main()
