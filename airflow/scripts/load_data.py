
import pandas as pd
from pathlib import Path


def load_flight_data():
    """Load the flight dataset from the project data directory."""

    project_root = Path(__file__).resolve().parents[2]
    data_path = project_root / "data" / "raw" / "flights.csv"

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)

    print(f"Dataset loaded successfully.")
    print(f"Dataset shape: {df.shape}")

    return df


if __name__ == "__main__":
    flight_df = load_flight_data()
    print(flight_df.head())
