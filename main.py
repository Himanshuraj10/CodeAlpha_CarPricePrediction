"""Main entry point for the Car Price Prediction with Machine Learning project."""

from pathlib import Path
import sys

from src.data_loader import get_dataset_overview, load_car_data
from src.preprocessing import preprocess_car_data
from src.modeling import (
    generate_all_charts,
    predict_car_price,
    save_model,
    train_and_evaluate_models,
)


def main() -> int:
    """Run preprocessing, model training/evaluation, model saving, and chart generation."""
    project_root = Path(__file__).resolve().parent
    data_dir = project_root / "data"
    charts_dir = project_root / "outputs" / "charts"
    model_path = project_root / "models" / "best_car_price_model.joblib"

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
    print("\n2. DATA PREPROCESSING, FILTERING & FEATURE ENGINEERING")
    print(
        f"  - Duplicates removed: {clean_report['duplicates_removed']}\n"
        f"  - Motorcycle/two-wheeler records removed: {clean_report['two_wheelers_removed']}\n"
        f"  - Target nulls dropped: {clean_report['target_nulls_dropped']} | "
        f"Invalid rows removed: {clean_report['invalid_rows_removed']}\n"
        f"  - Feature nulls detected (imputed in pipeline): {clean_report['feature_nulls_detected']}\n"
        f"  - Clean used-car rows: {clean_report['clean_rows']} "
        f"({clean_report['unique_car_names']} unique car models)\n"
        f"  - Years: {clean_report['year_min']} to {clean_report['year_max']} "
        f"(Car_Age reference year: {clean_report['reference_year_for_age']})"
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
    print(f"\n  -> Best Model Selected (by 5-Fold CV R2): {eval_results['best_model_name']}")

    saved_path = save_model(eval_results["best_pipeline"], model_path)
    if not saved_path.exists() or saved_path.stat().st_size == 0:
        print(f"\n[ERROR] Saved model missing or empty: {saved_path}", file=sys.stderr)
        return 1
    print(f"\n5. MODEL SAVED\n  - {saved_path.relative_to(project_root)} ({saved_path.stat().st_size} bytes)")

    sample_car = {
        "Present_Price": 9.85,
        "Driven_kms": 25000,
        "Year": 2016,
        "Fuel_Type": "Petrol",
        "Selling_type": "Dealer",
        "Transmission": "Manual",
        "Owner": 0,
    }
    direct_price = predict_car_price(
        sample_car,
        pipeline=eval_results["best_pipeline"],
        reference_year=clean_report["reference_year_for_age"],
    )
    loaded_price = predict_car_price(
        sample_car,
        model_path=saved_path,
        reference_year=clean_report["reference_year_for_age"],
    )
    if abs(direct_price - loaded_price) > 1e-9:
        print(
            f"\n[ERROR] Loaded model prediction ({loaded_price}) != fitted pipeline ({direct_price})",
            file=sys.stderr,
        )
        return 1
    print("\n6. SAMPLE NEW CAR PREDICTION (Verified Against Saved Model)")
    print(f"  - Input: {sample_car}")
    print(f"  - Predicted Selling Price: {loaded_price:.2f} Lakhs INR")

    chart_paths = generate_all_charts(df, eval_results, charts_dir)
    print("\n7. CHARTS GENERATED")
    for path in chart_paths:
        if not path.exists() or path.stat().st_size == 0:
            print(f"\n[ERROR] Chart missing or empty: {path}", file=sys.stderr)
            return 1
        print(f"  - {path.relative_to(project_root)} ({path.stat().st_size} bytes)")

    print("\nPipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
