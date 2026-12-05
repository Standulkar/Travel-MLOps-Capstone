
import json
import joblib
import mlflow
import mlflow.sklearn

from pathlib import Path


def track_model():

    project_root = Path(__file__).resolve().parents[2]

    artifacts_dir = project_root / "airflow" / "artifacts"

    model_path = artifacts_dir / "flight_price_random_forest.joblib"
    metrics_path = artifacts_dir / "evaluation_metrics.json"

    # Load trained model and evaluation metrics
    model = joblib.load(model_path)

    with open(metrics_path, "r") as file:
        metrics = json.load(file)

    # Configure local MLflow tracking database
    tracking_dir = project_root / "airflow" / "mlflow_tracking"
    tracking_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = tracking_dir / "mlflow.db"

    mlflow.set_tracking_uri(
        f"sqlite:///{tracking_uri.as_posix()}"
    )

    mlflow.set_experiment("Flight_Price_Regression_Airflow")

    # Log model parameters and evaluation metrics
    with mlflow.start_run(run_name="Random_Forest_Regression"):

        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("random_state", 42)

        mlflow.log_metrics(metrics)

        model_info = mlflow.sklearn.log_model(
            sk_model=model,
            name="random_forest_model",
            serialization_format="skops",
            skops_trusted_types=[
                "sklearn.tree._tree.Tree",
                "sklearn.compose._column_transformer._RemainderColsList"
            ],
            registered_model_name="Flight_Price_Random_Forest"
        )

        print(f"Registered Model: Flight_Price_Random_Forest")
        print(f"Model URI: {model_info.model_uri}")
        print("MLflow tracking completed.")
        print(f"Metrics logged: {metrics}")
        print(f"Run ID: {mlflow.active_run().info.run_id}")


if __name__ == "__main__":
    track_model()
