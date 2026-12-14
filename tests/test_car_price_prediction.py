"""Automated unit tests for the Car Price Prediction project."""

from pathlib import Path
import tempfile
import unittest

import pandas as pd

from src.data_loader import load_car_data
from src.modeling import predict_car_price, save_model, train_and_evaluate_models
from src.preprocessing import preprocess_car_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"


class TestCarPricePrediction(unittest.TestCase):
    """End-to-end tests for loading, preprocessing, training, saving, and prediction."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.raw_df = load_car_data(DATA_DIR)
        cls.clean_df, cls.report = preprocess_car_data(cls.raw_df)
        cls.eval_results = train_and_evaluate_models(cls.clean_df)

    def test_dataset_loading(self) -> None:
        self.assertGreater(len(self.raw_df), 0)
        self.assertIn("Selling_Price", self.raw_df.columns)
        with self.assertRaises(FileNotFoundError):
            load_car_data(PROJECT_ROOT / "non_existent_dir")

    def test_data_preprocessing(self) -> None:
        self.assertGreater(self.report["two_wheelers_removed"], 0)
        self.assertEqual(self.report["duplicates_removed"], 2)
        self.assertIn("Car_Age", self.clean_df.columns)
        self.assertTrue((self.clean_df["Car_Age"] >= 1).all())

        # Verify invalid negative rows are filtered out
        bad_row = self.raw_df.iloc[[0]].copy()
        bad_row["Present_Price"] = -5.0
        _, bad_report = preprocess_car_data(pd.concat([self.raw_df, bad_row], ignore_index=True))
        self.assertEqual(bad_report["invalid_rows_removed"], 1)

    def test_model_training_and_cv_selection(self) -> None:
        metrics = self.eval_results["metrics_df"]
        self.assertEqual(len(metrics), 4)
        for col in ("CV_R2_Mean", "Test_R2", "Test_MAE", "Test_MSE", "Test_RMSE"):
            self.assertIn(col, metrics.columns)
        # Best model must match the top row sorted by CV_R2_Mean
        self.assertEqual(self.eval_results["best_model_name"], metrics.iloc[0]["Model"])
        self.assertTrue(metrics["CV_R2_Mean"].is_monotonic_decreasing)

    def test_model_saving_and_prediction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_file = Path(tmp_dir) / "models" / "test_model.joblib"
            saved_path = save_model(self.eval_results["best_pipeline"], model_file)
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
            pred = predict_car_price(
                sample,
                model_path=saved_path,
                reference_year=self.report["reference_year_for_age"],
            )
            self.assertIsInstance(pred, float)
            self.assertGreater(pred, 0.0)

            # Test missing values & unseen category handling
            missing_sample = {
                "Present_Price": 9.85,
                "Driven_kms": None,
                "Year": 2016,
                "Fuel_Type": "Electric",
                "Selling_type": None,
                "Transmission": "Manual",
                "Owner": 0,
            }
            pred_missing = predict_car_price(missing_sample, model_path=saved_path)
            self.assertIsInstance(pred_missing, float)

            # Test invalid negative input raises ValueError
            with self.assertRaises(ValueError):
                predict_car_price(
                    {**sample, "Present_Price": -1.0}, model_path=saved_path
                )


if __name__ == "__main__":
    unittest.main()
