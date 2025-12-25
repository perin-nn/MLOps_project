"""Клиент для Triton Inference Server."""

import argparse

import numpy as np


def predict_with_triton(
    server_url: str = "localhost:8001",
    model_name: str = "stock_price_onnx",
    input_data: np.ndarray = None,
    model_version: str = "1",
):
    """Предсказание через Triton."""
    try:
        import tritonclient.http as httpclient
    except ImportError:
        print("tritonclient не установлен")
        print("Установка: pip install tritonclient[http]")
        return None

    try:
        triton_client = httpclient.InferenceServerClient(url=server_url)
    except Exception as e:
        print(f"Не удалось подключиться к Triton: {e}")
        return None

    if not triton_client.is_server_live():
        print("Triton server не запущен")
        return None

    if not triton_client.is_server_ready():
        print("Triton server не готов")
        return None

    if not triton_client.is_model_ready(model_name, model_version):
        print(f"Модель {model_name} не готова")
        return None

    # Подготовка данных
    if input_data is None:
        input_data = np.random.randn(1, 60, 1).astype(np.float32)
    else:
        input_data = input_data.astype(np.float32)

    # Создание input
    inputs = []
    inputs.append(httpclient.InferInput("input", input_data.shape, "FP32"))
    inputs[0].set_data_from_numpy(input_data)

    # Создание output
    outputs = []
    outputs.append(httpclient.InferRequestedOutput("output"))

    # Инференс
    response = triton_client.infer(
        model_name=model_name,
        model_version=model_version,
        inputs=inputs,
        outputs=outputs,
    )

    predictions = response.as_numpy("output")

    return predictions


def main():
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="Triton клиент")
    parser.add_argument("--server_url", type=str, default="localhost:8001")
    parser.add_argument("--model_name", type=str, default="stock_price_onnx")
    parser.add_argument("--model_version", type=str, default="1")
    parser.add_argument("--batch_size", type=int, default=1)

    args = parser.parse_args()

    test_data = np.random.randn(args.batch_size, 60, 1).astype(np.float32)

    predictions = predict_with_triton(
        server_url=args.server_url,
        model_name=args.model_name,
        input_data=test_data,
        model_version=args.model_version,
    )

    if predictions is not None:
        print(f"Предсказания: {predictions}")


if __name__ == "__main__":
    main()
