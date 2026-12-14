# Car Price Prediction with Machine Learning

## Project Overview

This project builds and evaluates regression models to predict used car selling prices (`Selling_Price`, in Lakhs INR) using Python, Pandas, Scikit-learn, Matplotlib, and Seaborn (CodeAlpha Data Science Internship — Task 3). It covers data cleaning, filtering out motorcycle/two-wheeler records so the models train strictly on used cars, missing-value imputation, feature engineering (`Car_Age`), Exploratory Data Analysis (EDA), cross-validation model selection, `joblib` model persistence, and a reusable prediction function.

## Objectives

- Load, validate, and clean `car data.csv` (remove exact duplicates, filter out non-car two-wheeler records, and validate numeric bounds).
- Handle missing values consistently across training and inference using `SimpleImputer`.
- Engineer domain-relevant features such as `Car_Age`.
- Explore relationships between selling price, showroom price (`Present_Price`), kilometers driven (`Driven_kms`), car age, fuel type, seller type, and transmission.
- Build reproducible `scikit-learn` preprocessing and regression pipelines, select the best model via 5-fold cross-validation, evaluate on an unbiased 20% test split, and save the best pipeline for reuse.

## Dataset Description

- **Source:** Cardekho Used Car Dataset (CodeAlpha Task 3 / Kaggle `car data.csv`).
- **File:** `data/car data.csv`
- **Raw shape:** 301 rows × 9 columns (0 missing values).
- **Filtering & Cleaning:**
  - Removed **2** exact duplicate rows.
  - Filtered out **101** motorcycle/two-wheeler records (brands/models such as `Bajaj`, `Hero`, `Honda Activa/CB/CBR`, `KTM`, `Royal Enfield`, `TVS`, `Yamaha`, `Suzuki Access`) using `is_two_wheeler()` in `src/preprocessing.py` so the dataset focuses strictly on used cars.
  - Validated numeric columns for non-negative prices/kilometers/owner counts and plausible manufacturing years (`0` invalid rows removed).
  - **Clean used-car dataset:** **198** rows across **37** unique car models (`Year` 2003–2018).
- **Target:** `Selling_Price` (Lakhs INR; mean = 6.60, median = 5.25, std = 5.04, range = 0.35–35.00).
- **Features:** `Present_Price`, `Driven_kms`, `Car_Age`, `Owner` (0, 1, 3), `Fuel_Type` (`Petrol`, `Diesel`, `CNG`), `Selling_type` (`Dealer`, `Individual`), `Transmission` (`Manual`, `Automatic`).

## Technologies Used

- **Python** (3.x)
- **Pandas & NumPy** — data cleaning, filtering, feature engineering, and numerical processing
- **Scikit-learn** — `SimpleImputer`, `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `Pipeline`, regression models, and cross-validation
- **Joblib** — saving and loading the trained regression pipeline
- **Matplotlib & Seaborn** — EDA and model evaluation visualizations
- **Jupyter Notebook** — interactive analysis

## Project Structure

```text
CodeAlpha_CarPricePrediction/
├── data/
│   └── car data.csv
├── models/
│   └── best_car_price_model.joblib
├── notebooks/
│   └── car_price_prediction.ipynb
├── outputs/
│   └── charts/
│       ├── 01_selling_price_distribution.png
│       ├── 02_feature_relationships.png
│       ├── 03_categorical_price_analysis.png
│       ├── 04_correlation_heatmap.png
│       ├── 05_model_comparison.png
│       └── 06_actual_vs_predicted_and_residuals.png
├── src/
│   ├── data_loader.py
│   ├── preprocessing.py
│   └── modeling.py
├── tests/
│   └── test_car_price_prediction.py
├── main.py
├── requirements.txt
├── README.md
├── PROJECT_REPORT.md
└── .gitignore
```

## Installation (Windows PowerShell)

Clone the repository, navigate into the `CodeAlpha_CarPricePrediction` folder, create a virtual environment, activate it, and install dependencies:

```powershell
git clone https://github.com/Himanshuraj10/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Execution (Windows PowerShell)

Run the complete preprocessing, training, evaluation, model-saving, sample prediction, and chart-generation pipeline:

```powershell
python main.py
```

Run the automated unit tests:

```powershell
python -m unittest discover -s tests -v
```

To open and run the interactive Jupyter Notebook:

```powershell
jupyter notebook notebooks/car_price_prediction.ipynb
```

## Model Saving & Prediction Usage

Running `python main.py` automatically creates the `models/` directory and saves the best-performing `scikit-learn` pipeline (selected by 5-fold cross-validation R², including missing-value imputation, scaling, and one-hot encoding) to `models/best_car_price_model.joblib`.

You can predict the selling price (in Lakhs INR) for a new used car using `predict_car_price` from `src/modeling.py`:

```python
from pathlib import Path
from src.modeling import predict_car_price

sample_car = {
    "Present_Price": 9.85,
    "Driven_kms": 25000,
    "Year": 2016,
    "Fuel_Type": "Petrol",
    "Selling_type": "Dealer",
    "Transmission": "Manual",
    "Owner": 0,
}

price = predict_car_price(
    sample_car,
    model_path=Path("models/best_car_price_model.joblib"),
)
print(f"Predicted Selling Price: {price:.2f} Lakhs INR")
# Output: Predicted Selling Price: 8.14 Lakhs INR
```

## Model Evaluation Results (80/20 Train-Test Split, `random_state=42`)

- **Train shape:** (158, 7) | **Test shape:** (40, 7)
- **Model Selection Criterion:** 5-fold Cross-Validation R² on the training split (**Gradient Boosting** selected with CV R² = **0.9156**).

| Model | 5-Fold CV R² | Test R² | Test MAE (Lakhs) | Test MSE | Test RMSE (Lakhs) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gradient Boosting** *(Selected)* | **0.9156** | 0.7946 | 1.1137 | 6.9324 | 2.6329 |
| Random Forest | 0.8893 | 0.7998 | **1.1019** | 6.7549 | 2.5990 |
| Ridge Regression | 0.8361 | **0.8026** | 1.4123 | **6.6616** | **2.5810** |
| Linear Regression | 0.8303 | 0.7971 | 1.4220 | 6.8460 | 2.6165 |

## Visualizations

All charts are saved in `outputs/charts/`:

1. `01_selling_price_distribution.png` — Histogram + KDE and boxplot of `Selling_Price`.
2. `02_feature_relationships.png` — `Present_Price` vs. `Selling_Price` (by `Fuel_Type`) and `Car_Age` vs. `Selling_Price` (by `Transmission`).
3. `03_categorical_price_analysis.png` — Selling price boxplots across `Fuel_Type`, `Selling_type`, and `Transmission`.
4. `04_correlation_heatmap.png` — Correlation matrix of numeric features and `Selling_Price`.
5. `05_model_comparison.png` — 5-fold CV R² and Test RMSE comparison across the 4 regression models.
6. `06_actual_vs_predicted_and_residuals.png` — Actual vs. predicted scatter and residual plot for the selected model (`Gradient Boosting`).

## Limitations & Conclusion

- **Sample Size:** After removing duplicates and two-wheelers, 198 used-car records remain (158 train / 40 test), so high-priced luxury vehicles in the test split still influence squared-error metrics.
- **Rare Categories:** `Fuel_Type = CNG` has only 2 observations, so `OneHotEncoder(handle_unknown="ignore")` is used to handle folds without CNG samples.
- **High-Cardinality Names:** `Car_Name` has 37 unique car models across 198 rows and was excluded from model features to prevent overfitting; showroom `Present_Price` captures vehicle tier.
- **Conclusion:** Non-linear ensemble models (`Gradient Boosting` and `Random Forest`) generalize noticeably better in 5-fold cross-validation (`0.9156` and `0.8893`) than linear baselines (`0.8361` and `0.8303`), making `Gradient Boosting` the strongest overall model for predicting used car prices.
