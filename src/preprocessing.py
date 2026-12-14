"""Data cleaning and feature engineering utilities for Car Price Prediction."""

import pandas as pd


TARGET_COL = "Selling_Price"
NUMERIC_FEATURES = ["Present_Price", "Driven_kms", "Car_Age", "Owner"]
CATEGORICAL_FEATURES = ["Fuel_Type", "Selling_type", "Transmission"]


def preprocess_car_data(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """
    Clean 'car data.csv' and engineer domain-relevant features.

    Steps:
    - Strip whitespace from column names and string columns.
    - Drop exact duplicate rows and record exact count removed.
    - Convert numeric columns explicitly.
    - Engineer 'Car_Age' = (max(Year) + 1) - Year so all cars have age >= 1.
    """
    df = raw_df.copy()
    df.columns = [col.strip() for col in df.columns]

    string_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in string_cols:
        df[col] = df[col].astype("string").str.strip()

    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)

    for col in ["Year", "Selling_Price", "Present_Price", "Driven_kms", "Owner"]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    reference_year = int(df["Year"].max()) + 1
    df["Car_Age"] = reference_year - df["Year"]

    report = {
        "raw_rows": int(raw_df.shape[0]),
        "duplicates_removed": duplicate_count,
        "clean_rows": int(df.shape[0]),
        "remaining_nulls": int(df.isna().sum().sum()),
        "reference_year_for_age": reference_year,
        "year_min": int(df["Year"].min()),
        "year_max": int(df["Year"].max()),
        "unique_car_names": int(df["Car_Name"].nunique()),
    }
    return df, report
