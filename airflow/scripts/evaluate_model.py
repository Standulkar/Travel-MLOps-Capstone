
import joblib
import json
from pathlib import Path

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from preprocess_data import preprocess_flight_data


def evaluate_model():

    # Load test data using the established preprocessing approach
    X_train, X_test, y_train, y_test = preprocess_flight_data()

    project_root = Path(__file__).resolve().parents[2]

    model_path = (
        project_root
        / "airflow"
        / "artifacts"
        / "flight_price_random_forest.joblib"
    )

    model = joblib.load(model_path)

    # Generate predictions
    predictions = model.predict(X_test)

    # Calculate evaluation metrics
    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("Model evaluation completed.")
    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.6f}")

    # Save evaluation metrics
    metrics = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    metrics_path = (
        project_root / "airflow" / "artifacts" / "evaluation_metrics.json"
    )

    with open(metrics_path, "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"Metrics saved at: {metrics_path}")

    return metrics


if __name__ == "__main__":
    evaluate_model()
