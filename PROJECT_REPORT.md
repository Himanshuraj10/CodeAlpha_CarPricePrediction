# Project Report: Car Price Prediction with Machine Learning

## 1. Executive Summary

This report summarizes data preprocessing, two-wheeler filtering, missing-value handling, exploratory analysis, feature engineering, and regression modeling on `car data.csv`. After removing 2 exact duplicate records and filtering out 101 motorcycle/two-wheeler records (leaving **198** used-car observations), four regression models were trained using an 80/20 train-test split and 5-fold cross-validation. **Gradient Boosting** achieved the highest 5-fold CV R² (**0.9156**) and was selected as the best model, achieving Test R² = **0.7946**, Test MAE = **1.1137**, Test MSE = **6.9324**, and Test RMSE = **2.6329** on the held-out test set.

## 2. Dataset & Preprocessing

- **Raw Shape:** 301 rows × 9 columns (`Car_Name`, `Year`, `Selling_Price`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`).
- **Duplicates:** 2 exact duplicate rows were detected and removed.
- **Motorcycle Filtering:** 101 two-wheeler records (`Bajaj`, `Hero`, `Honda Activa/CB/CBR`, `KTM`, `Royal Enfield`, `TVS`, `Yamaha`, `Suzuki Access`, etc.) were removed via `is_two_wheeler()`, leaving **198** used-car rows across **37** unique car models.
- **Validation & Missing Value Handling:** Numeric columns are validated for non-negative values and plausible manufacturing years (`0` invalid rows removed). Rows with missing `Selling_Price` are dropped (`0` in current dataset); numeric feature nulls are imputed with the median (`SimpleImputer(strategy="median")`) and categorical feature nulls with the most frequent category (`SimpleImputer(strategy="most_frequent")`) inside the `scikit-learn` pipeline.
- **Feature Engineering:** Derived `Car_Age = 2019 - Year` (`2019 = max(Year) + 1`), ranging from 1 to 16 years.

## 3. Target Summary (`Selling_Price` in Lakhs INR, Used Cars Only)

- **Mean:** 6.60 | **Median:** 5.25 | **Std:** 5.04 | **Min:** 0.35 | **Max:** 35.00

## 4. Model Comparison (80/20 Split, `random_state=42`, Selected by 5-Fold CV R²)

| Model | 5-Fold CV R² | Test R² | Test MAE | Test MSE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Gradient Boosting *(Selected)* | 0.9156 | 0.7946 | 1.1137 | 6.9324 | 2.6329 |
| Random Forest | 0.8893 | 0.7998 | 1.1019 | 6.7549 | 2.5990 |
| Ridge Regression | 0.8361 | 0.8026 | 1.4123 | 6.6616 | 2.5810 |
| Linear Regression | 0.8303 | 0.7971 | 1.4220 | 6.8460 | 2.6165 |

## 5. Model Persistence & Inference

- The selected pipeline (`Gradient Boosting`) is saved to `models/best_car_price_model.joblib` via `joblib.dump`.
- `predict_car_price()` validates inputs, computes `Car_Age`, loads the saved pipeline, and applies identical preprocessing to return predicted prices in Lakhs INR.
- Verified sample prediction (`Present_Price=9.85`, `Driven_kms=25000`, `Year=2016`, `Fuel_Type='Petrol'`, `Selling_type='Dealer'`, `Transmission='Manual'`, `Owner=0`): **8.14 Lakhs INR**.
