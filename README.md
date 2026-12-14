# Car Price Prediction with Machine Learning

## Project Overview

This project builds and evaluates regression models to predict used car selling prices (`Selling_Price`, in Lakhs INR) using Python, Pandas, Scikit-learn, Matplotlib, and Seaborn. It covers data cleaning, feature engineering (`Car_Age`), Exploratory Data Analysis (EDA), preprocessing pipelines, and model comparison across Linear Regression, Ridge Regression, Random Forest, and Gradient Boosting.

## Objectives

- Load, validate, and clean `car data.csv` (handle duplicate records without dropping valid data).
- Engineer domain-relevant features such as `Car_Age`.
- Explore relationships between selling price, showroom price (`Present_Price`), kilometers driven (`Driven_kms`), car age, fuel type, seller type, and transmission.
- Build reproducible `scikit-learn` preprocessing and regression pipelines.
- Compare models using 5-fold cross-validation R², Test R², RMSE, and MAE.

## Dataset Description

- **File:** `data/car data.csv`
- **Raw shape:** 301 rows × 9 columns (2 exact duplicate rows removed → **299 unique rows**, 0 missing values).
- **Target:** `Selling_Price` (Lakhs INR; mean = 4.59, median = 3.51, range = 0.10–35.00).
- **Features:** `Car_Name`, `Year` (2003–2018), `Present_Price`, `Driven_kms`, `Fuel_Type` (`Petrol`, `Diesel`, `CNG`), `Selling_type` (`Dealer`, `Individual`), `Transmission` (`Manual`, `Automatic`), `Owner` (0, 1, 3).

## Technologies Used

- **Python** (3.x)
- **Pandas & NumPy** — data cleaning, feature engineering, and numerical processing
- **Scikit-learn** — `ColumnTransformer`, `OneHotEncoder`, `StandardScaler`, `Pipeline`, regression models, and cross-validation
- **Matplotlib & Seaborn** — EDA and model evaluation visualizations
- **Jupyter Notebook** — interactive analysis

## Project Structure

```text
CodeAlpha_CarPricePrediction/
├── data/
│   └── car data.csv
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

Run the complete preprocessing, training, evaluation, and chart-generation pipeline:

```powershell
python main.py
```

To open and run the interactive Jupyter Notebook:

```powershell
jupyter notebook notebooks/car_price_prediction.ipynb
```

## Model Evaluation Results (80/20 Train-Test Split)

- **Train shape:** (239, 7) | **Test shape:** (60, 7)

| Model | 5-Fold CV R² | Test R² | Test RMSE (Lakhs) | Test MAE (Lakhs) |
| :--- | :---: | :---: | :---: | :---: |
| **Ridge Regression** | 0.8692 | **0.7530** | **2.5229** | 1.4869 |
| Linear Regression | 0.8681 | 0.7527 | 2.5245 | 1.4725 |
| Gradient Boosting | **0.8778** | 0.7180 | 2.6961 | **1.1929** |
| Random Forest | 0.8769 | 0.5292 | 3.4835 | 1.4628 |

## Visualizations

All charts are saved in `outputs/charts/`:

1. `01_selling_price_distribution.png` — Histogram + KDE and boxplot of `Selling_Price`.
2. `02_feature_relationships.png` — `Present_Price` vs. `Selling_Price` (by `Fuel_Type`) and `Car_Age` vs. `Selling_Price` (by `Transmission`).
3. `03_categorical_price_analysis.png` — Selling price boxplots across `Fuel_Type`, `Selling_type`, and `Transmission`.
4. `04_correlation_heatmap.png` — Correlation matrix of numeric features and `Selling_Price`.
5. `05_model_comparison.png` — Test R² and Test RMSE comparison across the 4 regression models.
6. `06_actual_vs_predicted_and_residuals.png` — Actual vs. predicted scatter and residual plot for the best model (`Ridge Regression`).

## Limitations

- **Sample Size:** With 299 unique rows, a single high-priced outlier car in the 60-row test split noticeably affects Test R² and RMSE across models.
- **Rare Categories:** `Fuel_Type = CNG` has only 2 observations, so `OneHotEncoder(handle_unknown="ignore")` is used to handle folds without CNG samples.
- **High-Cardinality Names:** `Car_Name` has 98 unique values across 299 rows and was excluded from model features to prevent overfitting; showroom `Present_Price` captures vehicle tier.
