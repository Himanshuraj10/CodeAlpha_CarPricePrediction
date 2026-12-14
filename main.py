"""Main entry point for the Car Price Prediction with Machine Learning project."""

from pathlib import Path
import sys

from src.data_loader import DATASET_FILENAME, get_dataset_overview, load_car_data
from src.preprocessing import preprocess_car_data
from src.modeling import generate_all_charts, train_and_evaluate_models


def main() -> int:
    """Run data loading, preprocessing, model training/evaluation, and chart generation."""
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    charts_dir = project_root / "outputs" / "charts"

    print("=" * 72)
    print("CAR PRICE PREDICTION WITH MACHINE LEARNING")
    print("=" * 72)

    try:
        raw_df = load_car_data(data_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        return 1

    overview = get_dataset_overview(raw_df)
    print("\n1. RAW DATASET OVERVIEW")
    print(
        f"  - {overview['name']}: {overview['rows']} rows x {overview['columns']} cols | "
        f"missing: {overview['missing_values']} | duplicates: {overview['duplicate_rows']}"
    )

    df, clean_report = preprocess_car_data(raw_df)
    print("\n2. DATA PREPROCESSING & FEATURE ENGINEERING")
    print(
        f"  - Clean rows: {clean_report['clean_rows']} "
        f"({clean_report['duplicates_removed']} exact duplicates removed)\n"
        f"  - Years: {clean_report['year_min']} to {clean_report['year_max']} "
        f"(Car_Age reference year: {clean_report['reference_year_for_age']})\n"
        f"  - Unique car names: {clean_report['unique_car_names']} | "
        f"Remaining nulls: {clean_report['remaining_nulls']}"
    )

    print("\n3. TARGET SUMMARY (Selling_Price in Lakhs INR)")
    print(
        f"  - Mean={df['Selling_Price'].mean():.2f}, "
        f"Median={df['Selling_Price'].median():.2f}, "
        f"Std={df['Selling_Price'].std():.2f}, "
        f"Min={df['Selling_Price'].min():.2f}, "
        f"Max={df['Selling_Price'].max():.2f}"
    )

    eval_results = train_and_evaluate_models(df)
    print("\n4. MODEL TRAINING & EVALUATION (80/20 Train-Test Split)")
    print(
        f"  - Train shape: {eval_results['X_train_shape']} | "
        f"Test shape: {eval_results['X_test_shape']}"
    )
    print(eval_results["metrics_df"].to_string(index=False))
    print(f"\n  -> Best Model by Test R2: {eval_results['best_model_name']}")

    chart_paths = generate_all_charts(df, eval_results, charts_dir)
    print("\n5. CHARTS GENERATED")
    for path in chart_paths:
        print(f"  - {path.relative_to(project_root)}")

    print("\nPipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
