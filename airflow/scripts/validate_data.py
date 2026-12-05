
from load_data import load_flight_data


def validate_flight_data():

    df = load_flight_data()

    required_columns = [
        "travelCode",
        "userCode",
        "from",
        "to",
        "flightType",
        "price",
        "time",
        "distance",
        "agency",
        "date"
    ]

    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    if df["price"].isnull().any():
        raise ValueError("Target column 'price' contains missing values.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    print("Data validation successful.")
    print(f"Validated rows: {len(df)}")

    return True


if __name__ == "__main__":
    validate_flight_data()
