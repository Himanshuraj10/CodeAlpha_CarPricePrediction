"""Data cleaning, validation, filtering, and feature engineering utilities."""

import pandas as pd


TARGET_COL = "Selling_Price"
NUMERIC_FEATURES = ["Present_Price", "Driven_kms", "Car_Age", "Owner"]
CATEGORICAL_FEATURES = ["Fuel_Type", "Selling_type", "Transmission"]

# Known two-wheeler (motorcycle/scooter) prefixes in 'car data.csv'
TWO_WHEELER_PREFIXES = (
    "activa",
    "bajaj",
    "hero",
    "honda activa",
    "honda cb",
    "honda cbr",
    "honda dream",
    "honda karizma",
    "hyosung",
    "ktm",
    "mahindra mojo",
    "royal enfield",
    "suzuki access",
    "tvs",
    "um renegade",
    "yamaha",
)


def is_two_wheeler(car_name: str) -> bool:
    """Return True if Car_Name corresponds to a motorcycle or scooter."""
    normalized = str(car_name).strip().lower()
    return normalized.startswith(TWO_WHEELER_PREFIXES)


def preprocess_car_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean 'car data.csv', remove motorcycle records, validate values, and engineer features.

    Steps:
    - Strip whitespace from column names and string columns.
    - Drop exact duplicate rows and record exact count removed.
    - Filter out motorcycle/two-wheeler records so only used cars remain.
    - Coerce numeric columns and drop rows with missing target ('Selling_Price').
    - Validate numeric bounds (non-negative prices/kms/owner, Year >= 1900).
    - Engineer 'Car_Age' = (max(Year) + 1) - Year.
    """
    df = raw_df.copy()
    df.columns = [col.strip() for col in df.columns]

    string_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        df[col] = df[col].astype("string").str.strip()

    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    two_wheeler_mask = df["Car_Name"].apply(is_two_wheeler)
    two_wheelers_removed = int(two_wheeler_mask.sum())
    df = df[~two_wheeler_mask].reset_index(drop=True)

    for col in ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    target_nulls_dropped = int(df[TARGET_COL].isna().sum())
    if target_nulls_dropped > 0:
        df = df.dropna(subset=[TARGET_COL]).reset_index(drop=True)

    # Validate non-negative values and plausible manufacturing years
    invalid_mask = (
        (df["Selling_Price"] < 0)
        | (df["Present_Price"] < 0)
        | (df["Driven_kms"] < 0)
        | (df["Owner"] < 0)
        | (df["Year"] < 1900)
    )
    invalid_rows_removed = int(invalid_mask.sum())
    if invalid_rows_removed > 0:
        df = df[~invalid_mask].reset_index(drop=True)

    if df["Year"].isna().any():
        df["Year"] = df["Year"].fillna(df["Year"].median())

    reference_year = int(df["Year"].max()) + 1
    df["Car_Age"] = reference_year - df["Year"]

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    feature_nulls_detected = int(df[feature_cols].isna().sum().sum())

    report = {
        "raw_rows": int(raw_df.shape[0]),
        "duplicates_removed": duplicate_count,
        "two_wheelers_removed": two_wheelers_removed,
        "target_nulls_dropped": target_nulls_dropped,
        "invalid_rows_removed": invalid_rows_removed,
        "feature_nulls_detected": feature_nulls_detected,
        "clean_rows": int(df.shape[0]),
        "reference_year_for_age": reference_year,
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "unique_car_names": int(df["Car_Name"].nunique()),
    }
    return df, report
