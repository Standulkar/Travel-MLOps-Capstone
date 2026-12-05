
import joblib
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline

from preprocess_data import preprocess_flight_data


def train_model():

    X_train, X_test, y_train, y_test = preprocess_flight_data()

    categorical_features = [
        "from",
        "to",
        "flightType",
        "agency"
    ]

    numerical_features = [
        "distance",
        "year",
        "month"
    ]

    # Preprocessing for categorical features
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            )
        ],
        remainder="passthrough"
    )

    # Random Forest pipeline
    model_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42
                )
            )
        ]
    )

    # Train model
    model_pipeline.fit(X_train, y_train)

    # Save trained model
    project_root = Path(__file__).resolve().parents[2]
    model_dir = project_root / "airflow" / "artifacts"
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "flight_price_random_forest.joblib"

    joblib.dump(model_pipeline, model_path)

    print("Model training completed successfully.")
    print(f"Model saved at: {model_path}")

    return model_pipeline, X_test, y_test


if __name__ == "__main__":
    train_model()
