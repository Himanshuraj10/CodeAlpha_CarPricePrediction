"""Model training, evaluation, persistence, prediction, and visualization."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COL


sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

DEFAULT_REFERENCE_YEAR = 2019


def build_preprocessor() -> ColumnTransformer:
    """Create preprocessing transformer with missing-value imputation, scaling, and encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )


def train_and_evaluate_models(
    df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> dict:
    """
    Train 4 regression models, select the best model by 5-fold CV R2,
    and evaluate all models on the held-out test set.
    """
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols]
    y = df[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, random_state=random_state
        ),
        "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
    }

    cv_records = []
    pipelines = {}

    # 1. Cross-validation on training set only (no test leakage)
    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("regressor", estimator),
            ]
        )
        cv_r2 = float(cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean())
        cv_records.append((name, cv_r2, pipe))

    # 2. Select best model strictly by highest 5-fold CV R2
    cv_records.sort(key=lambda item: item[1], reverse=True)
    best_model_name = cv_records[0][0]

    # 3. Fit on full training set and evaluate on held-out test set
    results = []
    best_pipe = None
    best_pred = None

    for name, cv_r2, pipe in cv_records:
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        r2 = float(r2_score(y_test, y_pred))
        mae = float(mean_absolute_error(y_test, y_pred))
        mse = float(mean_squared_error(y_test, y_pred))
        rmse = float(np.sqrt(mse))

        results.append(
            {
                "Model": name,
                "CV_R2_Mean": round(cv_r2, 4),
                "Test_R2": round(r2, 4),
                "Test_MAE": round(mae, 4),
                "Test_MSE": round(mse, 4),
                "Test_RMSE": round(rmse, 4),
            }
        )
        pipelines[name] = (pipe, y_pred)
        if name == best_model_name:
            best_pipe = pipe
            best_pred = y_pred

    metrics_df = pd.DataFrame(results)

    return {
        "metrics_df": metrics_df,
        "best_model_name": best_model_name,
        "best_pipeline": best_pipe,
        "X_train_shape": X_train.shape,
        "X_test_shape": X_test.shape,
        "y_test": y_test,
        "best_predictions": best_pred,
    }


def save_model(pipeline: Pipeline, model_path: Path) -> Path:
    """Persist the trained scikit-learn Pipeline to disk using joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    return model_path


def _validate_car_inputs(row: dict, reference_year: int) -> None:
    """Validate numeric car feature inputs when provided (non-None)."""
    for col in ("Present_Price", "Driven_kms", "Owner", "Car_Age"):
        val = row.get(col)
        if val is not None and not pd.isna(val):
            if float(val) < 0:
                raise ValueError(f"'{col}' must be non-negative, got {val}.")

    year = row.get("Year")
    if year is not None and not pd.isna(year):
        year_int = int(year)
        if year_int < 1900 or year_int > reference_year:
            raise ValueError(
                f"'Year' must be between 1900 and {reference_year}, got {year}."
            )


def predict_car_price(
    car_features: dict,
    model_path: Path | None = None,
    pipeline: Pipeline | None = None,
    reference_year: int = DEFAULT_REFERENCE_YEAR,
) -> float:
    """
    Predict used car selling price (in Lakhs INR) for a single car's features.

    Provide either a fitted `pipeline` or a `model_path` to a saved joblib pipeline.
    Accepts either `Car_Age` directly or `Year` (converted using `reference_year`).
    """
    if pipeline is None:
        if model_path is None:
            raise ValueError("Provide either 'pipeline' or 'model_path'.")
        if not model_path.exists():
            raise FileNotFoundError(f"Saved model not found at '{model_path}'.")
        pipeline = joblib.load(model_path)

    row = dict(car_features)
    _validate_car_inputs(row, reference_year)

    if "Car_Age" not in row or row["Car_Age"] is None:
        if "Year" in row and row["Year"] is not None:
            row["Car_Age"] = reference_year - int(row["Year"])
        else:
            row["Car_Age"] = np.nan

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    input_df = pd.DataFrame([{col: row.get(col, np.nan) for col in feature_cols}])
    predicted_price = float(pipeline.predict(input_df)[0])
    return round(max(0.0, predicted_price), 2)


def plot_selling_price_distribution(df: pd.DataFrame, charts_dir: Path) -> Path:
    """Save Chart 1: Distribution and boxplot of Selling_Price."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.histplot(df[TARGET_COL], bins=25, kde=True, color="#1f4e78", ax=axes[0])
    axes[0].axvline(
        df[TARGET_COL].mean(),
        color="crimson",
        linestyle="--",
        linewidth=1.6,
        label=f"Mean ({df[TARGET_COL].mean():.2f})",
    )
    axes[0].axvline(
        df[TARGET_COL].median(),
        color="darkgreen",
        linestyle=":",
        linewidth=1.8,
        label=f"Median ({df[TARGET_COL].median():.2f})",
    )
    axes[0].set_title("Distribution of Used Car Selling Price (Lakhs INR)")
    axes[0].set_xlabel("Selling Price (Lakhs INR)")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    sns.boxplot(x=df[TARGET_COL], color="#6baed6", ax=axes[1])
    axes[1].set_title("Boxplot of Used Car Selling Price")
    axes[1].set_xlabel("Selling Price (Lakhs INR)")

    fig.tight_layout()
    out_path = charts_dir / "01_selling_price_distribution.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_feature_relationships(df: pd.DataFrame, charts_dir: Path) -> Path:
    """Save Chart 2: Present_Price and Car_Age relationships with Selling_Price."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    sns.scatterplot(
        data=df,
        x="Present_Price",
        y=TARGET_COL,
        hue="Fuel_Type",
        alpha=0.8,
        ax=axes[0],
    )
    axes[0].set_title("Present Price vs Selling Price by Fuel Type")
    axes[0].set_xlabel("Present Showroom Price (Lakhs INR)")
    axes[0].set_ylabel("Selling Price (Lakhs INR)")

    sns.scatterplot(
        data=df,
        x="Car_Age",
        y=TARGET_COL,
        hue="Transmission",
        alpha=0.8,
        ax=axes[1],
    )
    axes[1].set_title("Car Age vs Selling Price by Transmission")
    axes[1].set_xlabel("Car Age (Years)")
    axes[1].set_ylabel("Selling Price (Lakhs INR)")

    fig.tight_layout()
    out_path = charts_dir / "02_feature_relationships.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_categorical_price_analysis(df: pd.DataFrame, charts_dir: Path) -> Path:
    """Save Chart 3: Selling_Price across Fuel_Type, Selling_type, and Transmission."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    sns.boxplot(
        data=df, x="Fuel_Type", y=TARGET_COL, hue="Fuel_Type", legend=False, ax=axes[0]
    )
    axes[0].set_title("Selling Price by Fuel Type")
    axes[0].set_xlabel("Fuel Type")
    axes[0].set_ylabel("Selling Price (Lakhs INR)")

    sns.boxplot(
        data=df, x="Selling_type", y=TARGET_COL, hue="Selling_type", legend=False, ax=axes[1]
    )
    axes[1].set_title("Selling Price by Seller Type")
    axes[1].set_xlabel("Selling Type")
    axes[1].set_ylabel("Selling Price (Lakhs INR)")

    sns.boxplot(
        data=df, x="Transmission", y=TARGET_COL, hue="Transmission", legend=False, ax=axes[2]
    )
    axes[2].set_title("Selling Price by Transmission")
    axes[2].set_xlabel("Transmission")
    axes[2].set_ylabel("Selling Price (Lakhs INR)")

    fig.tight_layout()
    out_path = charts_dir / "03_categorical_price_analysis.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_correlation_heatmap(df: pd.DataFrame, charts_dir: Path) -> Path:
    """Save Chart 4: Correlation matrix for numeric variables."""
    cols = [TARGET_COL] + NUMERIC_FEATURES
    fig, ax = plt.subplots(figsize=(8, 6))
    corr = df[cols].corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Matrix: Numeric Car Features & Selling Price")
    fig.tight_layout()

    out_path = charts_dir / "04_correlation_heatmap.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_model_comparison(metrics_df: pd.DataFrame, charts_dir: Path) -> Path:
    """Save Chart 5: CV R2, Test R2, and Test RMSE comparison across regression models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    sns.barplot(
        data=metrics_df,
        x="CV_R2_Mean",
        y="Model",
        hue="Model",
        palette="viridis",
        legend=False,
        ax=axes[0],
    )
    axes[0].set_title("Model Comparison: 5-Fold CV R² (Higher is Better)")
    axes[0].set_xlabel("5-Fold CV R² Score")
    axes[0].set_ylabel("Model")
    axes[0].set_xlim(0, 1.05)

    sns.barplot(
        data=metrics_df,
        x="Test_RMSE",
        y="Model",
        hue="Model",
        palette="magma",
        legend=False,
        ax=axes[1],
    )
    axes[1].set_title("Model Comparison: Test RMSE (Lower is Better)")
    axes[1].set_xlabel("Test RMSE (Lakhs INR)")
    axes[1].set_ylabel("")

    fig.tight_layout()
    out_path = charts_dir / "05_model_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_actual_vs_predicted(
    y_test: pd.Series, y_pred: np.ndarray, model_name: str, charts_dir: Path
) -> Path:
    """Save Chart 6: Actual vs Predicted Selling Price and Residual Plot."""
    residuals = y_test.values - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))

    axes[0].scatter(y_test, y_pred, alpha=0.8, color="#1f4e78", edgecolors="white")
    min_val = min(float(y_test.min()), float(y_pred.min()))
    max_val = max(float(y_test.max()), float(y_pred.max()))
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=1.6, label="Ideal Fit")
    axes[0].set_title(f"Actual vs Predicted Price ({model_name})")
    axes[0].set_xlabel("Actual Selling Price (Lakhs INR)")
    axes[0].set_ylabel("Predicted Selling Price (Lakhs INR)")
    axes[0].legend()

    axes[1].scatter(y_pred, residuals, alpha=0.8, color="#d95f02", edgecolors="white")
    axes[1].axhline(0, color="black", linestyle="--", linewidth=1.4)
    axes[1].set_title(f"Residuals vs Predicted ({model_name})")
    axes[1].set_xlabel("Predicted Selling Price (Lakhs INR)")
    axes[1].set_ylabel("Residual (Actual - Predicted)")

    fig.tight_layout()
    out_path = charts_dir / "06_actual_vs_predicted_and_residuals.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_charts(
    df: pd.DataFrame, eval_results: dict, charts_dir: Path
) -> list[Path]:
    """Generate and save all EDA and model evaluation charts into charts_dir."""
    plt.switch_backend("Agg")
    charts_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_selling_price_distribution(df, charts_dir),
        plot_feature_relationships(df, charts_dir),
        plot_categorical_price_analysis(df, charts_dir),
        plot_correlation_heatmap(df, charts_dir),
        plot_model_comparison(eval_results["metrics_df"], charts_dir),
        plot_actual_vs_predicted(
            eval_results["y_test"],
            eval_results["best_predictions"],
            eval_results["best_model_name"],
            charts_dir,
        ),
    ]
