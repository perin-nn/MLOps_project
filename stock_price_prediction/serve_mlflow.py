"""MLflow Serving для модели."""

import argparse

import joblib
import mlflow
import torch
from mlflow.pyfunc import PythonModel

from stock_price_prediction.models.lightning_module import StockPriceLightningModule


class StockPriceMLflowWrapper(PythonModel):
    """MLflow обертка для модели."""

    def load_context(self, context):
        """Загрузка модели и scaler."""
        checkpoint_path = context.artifacts["model"]
        self.model = StockPriceLightningModule.load_from_checkpoint(checkpoint_path)
        self.model.eval()

        scaler_path = context.artifacts["scaler"]
        self.scaler = joblib.load(scaler_path)

    def predict(self, context, model_input):
        """Предсказание."""
        if hasattr(model_input, "values"):
            data = model_input.values
        else:
            data = model_input

        if data.ndim == 2:
            data = data.reshape(1, data.shape[0], data.shape[1])

        x = torch.FloatTensor(data)

        with torch.no_grad():
            predictions = self.model(x)

        predictions = predictions.numpy()

        predictions_rescaled = self.scaler.inverse_transform(predictions.reshape(-1, 1)).flatten()

        return predictions_rescaled


def register_model(
    model_name: str,
    checkpoint_path: str,
    scaler_path: str,
    registered_model_name: str = "stock_price_predictor",
):
    """Регистрация модели в MLflow."""
    mlflow.set_tracking_uri("http://127.0.0.1:8080")

    artifacts = {
        "model": checkpoint_path,
        "scaler": scaler_path,
    }

    with mlflow.start_run(run_name=model_name):
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=StockPriceMLflowWrapper(),
            artifacts=artifacts,
            registered_model_name=registered_model_name,
            pip_requirements=[
                "torch>=2.0.0",
                "pytorch-lightning>=2.0.0",
                "numpy>=1.24.0",
                "scikit-learn>=1.3.0",
                "joblib>=1.3.0",
            ],
        )

        run_id = mlflow.active_run().info.run_id

    return run_id


def main():
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="Регистрация модели для MLflow Serving")
    parser.add_argument("--checkpoint_path", type=str, default="models/AAPL_final.ckpt")
    parser.add_argument("--scaler_path", type=str, default="models/scaler.pkl")
    parser.add_argument("--model_name", type=str, default="stock_price_v1")
    parser.add_argument("--registered_model_name", type=str, default="stock_price_predictor")

    args = parser.parse_args()

    run_id = register_model(
        model_name=args.model_name,
        checkpoint_path=args.checkpoint_path,
        scaler_path=args.scaler_path,
        registered_model_name=args.registered_model_name,
    )

    print(f"mlflow models serve -m runs:/{run_id}/model -p 5001 --no-conda")


if __name__ == "__main__":
    main()
