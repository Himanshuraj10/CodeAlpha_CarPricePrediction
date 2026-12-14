"""Automated test suite for the Car Price Prediction pipeline."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.data_loader import load_car_data
from src.modeling import predict_car_price, save_model, train_and_evaluate_models
from src.preprocessing import preprocess_car_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


def _make_sample_car_dataframe() -> pd.DataFrame:
    """Create a small controlled DataFrame containing cars, duplicates, and two-wheelers."""
    rows = [
        ("city", 2016, 7.5, 10.0, 25000, "Petrol", "Dealer", "Manual", 0),
        ("city", 2016, 7.5, 10.0, 25000, "Petrol", "Dealer", "Manual", 0),  # exact duplicate
        ("swift", 2015, 4.8, 6.8, 32000, "Diesel", "Dealer", "Manual", 0),
        ("ciaz", 2017, 8.2, 10.5, 15000, "Petrol", "Dealer", "Automatic", 0),
        ("alto k10", 2014, 2.5, 3.8, 40000, "Petrol", "Dealer", "Manual", 1),
        ("innova", 2015, 11.5, 18.0, 55000, "Diesel", "Dealer", "Manual", 0),
        ("brio", 2013, 3.1, 5.5, 38000, "Petrol", "Individual", "Manual", 0),
        ("verna", 2017, 7.9, 10.2, 22000, "Diesel", "Dealer", "Manual", 0),
        ("jazz", 2016, 5.9, 8.4, 28000, "Petrol", "Dealer", "Manual", 0),
        ("fortuner", 2016, 19.5, 28.0, 45000, "Diesel", "Dealer", "Automatic", 0),
        ("creta", 2017, 10.5, 13.6, 18000, "Diesel", "Dealer", "Manual", 0),
        ("eon", 2014, 2.6, 4.4, 36000, "Petrol", "Dealer", "Manual", 0),
        ("ertiga", 2015, 6.2, 8.9, 41000, "Diesel", "Dealer", "Manual", 0),
        ("wagon r", 2014, 3.0, 4.5, 35000, "Petrol", "Dealer", "Manual", 0),
        ("baleno", 2017, 6.5, 8.1, 16000, "Petrol", "Dealer", "Manual", 0),
        ("amaze", 2015, 4.5, 6.4, 30000, "Diesel", "Dealer", "Manual", 0),
        ("i20", 2016, 5.6, 7.8, 24000, "Petrol", "Dealer", "Manual", 0),
        ("dzire", 2016, 5.8, 7.5, 27000, "Diesel", "Dealer", "Manual", 0),
        ("sx4", 2013, 4.2, 8.5, 48000, "Diesel", "Dealer", "Manual", 0),
        ("ritz", 2014, 3.4, 5.6, 33000, "Petrol", "Dealer", "Manual", 0),
        ("grand i10", 2016, 4.9, 6.2, 21000, "Petrol", "Dealer", "Manual", 0),
        ("Royal Enfield Classic 350", 2016, 1.1, 1.47, 12000, "Petrol", "Individual", "Manual", 0),
        ("Bajaj Pulsar 150", 2015, 0.45, 0.74, 22000, "Petrol", "Individual", "Manual", 0),
    ]
    cols = [
        "Car_Name",
        "Year",
        "Selling_Price",
        "Present_Price",
        "Driven_kms",
        "Fuel_Type",
        "Selling_type",
        "Transmission",
        "Owner",
    ]
    return pd.DataFrame(rows, columns=cols)


class TestCarPricePipeline(unittest.TestCase):
    """Tests covering loading, preprocessing, training, saving, loading, and prediction."""

    def test_01_dataset_loading_and_column_validation(self) -> None:
        df = load_car_data(DATA_DIR)
        self.assertGreater(len(df), 0)
        self.assertIn("Selling_Price", df.columns)
        with self.assertRaises(FileNotFoundError):
            load_car_data(PROJECT_ROOT / "non_existent_folder")
        with tempfile.TemporaryDirectory() as tmp_dir:
            bad_csv = Path(tmp_dir) / "car data.csv"
            pd.DataFrame({"Wrong_Col": [1, 2]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                load_car_data(Path(tmp_dir))

    def test_02_duplicate_and_two_wheeler_filtering_and_feature_engineering(self) -> None:
        raw = _make_sample_car_dataframe()
        clean, report = preprocess_car_data(raw)
        self.assertEqual(report["duplicates_removed"], 1)
        self.assertEqual(report["two_wheelers_removed"], 2)
        self.assertEqual(report["clean_rows"], 20)
        self.assertIn("Car_Age", clean.columns)
        self.assertTrue((clean["Car_Age"] >= 1).all())

    def test_03_missing_and_invalid_value_handling(self) -> None:
        raw = _make_sample_car_dataframe()
        raw.loc[2, "Driven_kms"] = None
        raw.loc[3, "Fuel_Type"] = None
        bad_row = raw.iloc[[4]].copy()
        bad_row["Present_Price"] = -2.0
        combined = pd.concat([raw, bad_row], ignore_index=True)

        clean, report = preprocess_car_data(combined)
        self.assertEqual(report["invalid_rows_removed"], 1)
        self.assertGreaterEqual(report["feature_nulls_detected"], 2)
        self.assertEqual(len(clean), 20)

    def test_04_training_cv_selection_saving_loading_and_prediction(self) -> None:
        raw = _make_sample_car_dataframe()
        clean, report = preprocess_car_data(raw)
        eval_results = train_and_evaluate_models(clean)

        metrics = eval_results["metrics_df"]
        self.assertEqual(len(metrics), 4)
        for col in ("CV_R2_Mean", "Test_R2", "Test_MAE", "Test_MSE", "Test_RMSE"):
            self.assertIn(col, metrics.columns)
        self.assertEqual(eval_results["best_model_name"], metrics.iloc[0]["Model"])
        self.assertTrue(metrics["CV_R2_Mean"].is_monotonic_decreasing)

        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "models" / "best_car_price_model.joblib"
            saved_path = save_model(eval_results["best_pipeline"], model_file)
            self.assertTrue(saved_path.exists())

            sample = {
                "Present_Price": 9.85,
                "Driven_kms": 25000,
                "Year": 2016,
                "Fuel_Type": "Petrol",
                "Selling_type": "Dealer",
                "Transmission": "Manual",
                "Owner": 0,
            }
            pred_direct = predict_car_price(
                sample,
                pipeline=eval_results["best_pipeline"],
                reference_year=report["reference_year_for_age"],
            )
            pred_loaded = predict_car_price(
                sample,
                model_path=saved_path,
                reference_year=report["reference_year_for_age"],
            )
            self.assertEqual(pred_direct, pred_loaded)
            self.assertGreater(pred_loaded, 0.0)

            # Unseen categorical value handled safely
            unseen = {**sample, "Fuel_Type": "Hydrogen"}
            pred_unseen = predict_car_price(unseen, model_path=saved_path)
            self.assertIsInstance(pred_unseen, float)

            # Invalid input raises ValueError
            with self.assertRaises(ValueError):
                predict_car_price({**sample, "Driven_kms": -100}, model_path=saved_path)


if __name__ == "__main__":
    unittest.main()
