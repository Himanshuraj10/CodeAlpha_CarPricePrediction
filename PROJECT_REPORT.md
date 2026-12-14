# Project Report: Car Price Prediction with Machine Learning

## 1. Executive Summary

This report summarizes data preprocessing, exploratory analysis, feature engineering, and regression modeling on `car data.csv`. After removing 2 exact duplicate records (leaving 299 unique vehicles), four regression models were trained using an 80/20 train-test split and 5-fold cross-validation. **Ridge Regression** achieved the highest Test R² (**0.7530**, RMSE **2.5229** Lakhs INR), while **Gradient Boosting** achieved the highest 5-fold CV R² (**0.8778**) and lowest Test MAE (**1.1929** Lakhs INR).

## 2. Dataset & Preprocessing

- **Raw Shape:** 301 rows × 9 columns (`Car_Name`, `Year`, `Selling_Price`, `Present_Price`, `Driven_kms`, `Fuel_Type`, `Selling_type`, `Transmission`, `Owner`).
- **Missing Values:** 0 across all columns.
- **Duplicates:** 2 exact duplicate rows were detected and removed, leaving **299** unique rows.
- **Feature Engineering:** Derived `Car_Age = 2019 - Year` (where `2019 = max(Year) + 1`), ranging from 1 to 16 years.
- **Encoding & Scaling:** Numeric features (`Present_Price`, `Driven_kms`, `Car_Age`, `Owner`) were standardized with `StandardScaler`; categorical features (`Fuel_Type`, `Selling_type`, `Transmission`) were one-hot encoded with `OneHotEncoder(drop="first", handle_unknown="ignore")`.

## 3. Target Summary (`Selling_Price` in Lakhs INR)

- **Mean:** 4.59 | **Median:** 3.51 | **Std:** 4.98 | **Min:** 0.10 | **Max:** 35.00

## 4. Model Comparison (80/20 Split, `random_state=42`)

| Model | 5-Fold CV R² | Test R² | Test RMSE | Test MAE |
| :--- | :---: | :---: | :---: | :---: |
| Ridge Regression | 0.8692 | 0.7530 | 2.5229 | 1.4869 |
| Linear Regression | 0.8681 | 0.7527 | 2.5245 | 1.4725 |
| Gradient Boosting | 0.8778 | 0.7180 | 2.6961 | 1.1929 |
| Random Forest | 0.8769 | 0.5292 | 3.4835 | 1.4628 |

## 5. Limitations & Observations

1. **Test-Split Sensitivity:** With 60 test samples, a small number of high-price luxury vehicles disproportionately affects squared-error metrics (`Test_RMSE`, `Test_R2`), explaining why tree ensembles scored ~0.88 in 5-fold CV yet lower on the single test split.
2. **Rare Categories:** Only 2 `CNG` vehicles appear in the dataset.
3. **Excluded Identifier:** `Car_Name` (98 unique values) was excluded to avoid sparse high-dimensional overfitting, relying on `Present_Price` to capture vehicle segment.
