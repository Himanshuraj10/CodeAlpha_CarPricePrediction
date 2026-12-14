"""Data loading utilities for the Car Price Prediction project."""

from pathlib import Path
import pandas as pd


DATASET_FILENAME = "car data.csv"

REQUIRED_COLUMNS = {
    "Car_Name",
    "Year",
    "Selling_Price",
    "Present_Price",
    "Driven_kms",
    "Fuel_Type",
    "Selling_type",
    "Transmission",
    "Owner",
}


def load_car_data(data_dir: Path) -> pd.DataFrame:
    """Load and validate 'car data.csv' from data_dir."""
    file_path = data_dir / DATASET_FILENAME
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: '{file_path}'. "
            f"Please place '{DATASET_FILENAME}' inside the 'data/' directory."
        )

    df = pd.read_csv(file_path)
    stripped_cols = {col.strip() for col in df.columns}
    missing = sorted(REQUIRED_COLUMNS - stripped_cols)
    if missing:
        raise ValueError(
            f"Dataset '{DATASET_FILENAME}' is missing required columns: {missing}. "
            f"Found columns: {list(df.columns)}"
        )
    return df


def get_dataset_overview(df: pd.DataFrame) -> dict:
    """Return a concise structural overview of the raw DataFrame."""
    return {
        "name": DATASET_FILENAME,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": list(df.columns),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
    }
