
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from load_data import load_flight_data


def preprocess_flight_data():

    df = load_flight_data()

    # Convert date column into datetime format
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Extract year and month
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month

    # Select model features and target
    feature_columns = [
        "from",
        "to",
        "flightType",
        "agency",
        "distance",
        "year",
        "month"
    ]

    X = df[feature_columns]
    y = df["price"]

    # Group rows using unique feature combinations
    feature_groups = pd.factorize(
        pd.MultiIndex.from_frame(X)
    )[0]

    # Split data while keeping identical feature combinations together
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=feature_groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    print("Preprocessing completed successfully.")
    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")
    print(f"Features: {feature_columns}")

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    preprocess_flight_data()
