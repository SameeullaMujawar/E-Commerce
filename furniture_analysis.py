import os
import json
import re
import warnings
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

# -------------------------
# Config
# -------------------------
DATA_PATH = "ecommerce_furniture_dataset_2024.csv"  # <-- uses your uploaded file
SEED = 42

OUT_PLOTS_DIR = "plots"
OUT_MODELS_DIR = "models"
OUT_OUTPUTS_DIR = "outputs"

os.makedirs(OUT_PLOTS_DIR, exist_ok=True)
os.makedirs(OUT_MODELS_DIR, exist_ok=True)
os.makedirs(OUT_OUTPUTS_DIR, exist_ok=True)

# -------------------------
# Helper functions
# -------------------------
def _coerce_money(val):
    """Convert strings like '$1,234.56' to float. Leave numeric as is, NaN stays NaN."""
    if pd.isna(val):
        return np.nan
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val)
    # remove currency symbols, commas, spaces
    s = re.sub(r"[^0-9.\-]", "", s)
    try:
        return float(s) if s != "" else np.nan
    except ValueError:
        return np.nan

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # standardize column names
    df.columns = [c.strip() for c in df.columns]
    # expected columns: productTitle, originalPrice, price, sold, tagText
    expected = {"productTitle", "originalPrice", "price", "sold", "tagText"}
    missing = expected - set(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {missing}. Found: {list(df.columns)}")

    # Clean price columns
    df["price"] = df["price"].apply(_coerce_money)
    df["originalPrice"] = df["originalPrice"].apply(_coerce_money)

    # Clean tagText (strip/normalize)
    df["tagText"] = df["tagText"].astype(str).str.strip()

    # Compute discount percentage safely
    df["discount_percentage"] = np.where(
        (df["originalPrice"].notna()) & (df["originalPrice"] > 0),
        (df["originalPrice"] - df["price"]) / df["originalPrice"] * 100.0,
        np.nan,
    )

    # Basic sanity for sold
    # Try to coerce sold to numeric (just in case)
    df["sold"] = pd.to_numeric(df["sold"], errors="coerce")

    return df

def save_basic_eda_plots(df: pd.DataFrame) -> None:
    """Create and save EDA plots (matplotlib only). One plot per figure."""
    # Histogram: price
    plt.figure()
    df["price"].dropna().plot(kind="hist", bins=40)
    plt.title("Price Distribution")
    plt.xlabel("Price")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PLOTS_DIR, "price_distribution.png"))
    plt.close()

    # Histogram: sold
    plt.figure()
    df["sold"].dropna().plot(kind="hist", bins=40)
    plt.title("Sold Distribution")
    plt.xlabel("Units Sold")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PLOTS_DIR, "sold_distribution.png"))
    plt.close()

    # Scatter: price vs sold
    plt.figure()
    sub = df[["price", "sold"]].dropna()
    plt.scatter(sub["price"], sub["sold"], s=10)
    plt.title("Price vs. Sold")
    plt.xlabel("Price")
    plt.ylabel("Sold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PLOTS_DIR, "price_vs_sold.png"))
    plt.close()

    # Bar: tagText counts (top 15)
    plt.figure()
    tag_counts = df["tagText"].value_counts().head(15)
    tag_counts.plot(kind="bar")
    plt.title("Top 15 tagText Values")
    plt.xlabel("tagText")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PLOTS_DIR, "tagText_top15_counts.png"))
    plt.close()

    # Boxplot: sold by shipping type (derived from tagText: 'Free shipping' vs others)
    plt.figure()
    shipping_type = df.copy()
    shipping_type["shipping_type"] = np.where(
        shipping_type["tagText"].str.lower().str.contains("free shipping"), "Free shipping", "Other"
    )
    # Prepare data for boxplot
    data = [shipping_type.loc[shipping_type["shipping_type"] == g, "sold"].dropna() for g in ["Free shipping", "Other"]]
    plt.boxplot(data, labels=["Free shipping", "Other"], showfliers=False)
    plt.title("Sold by Shipping Type")
    plt.xlabel("Shipping Type")
    plt.ylabel("Sold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_PLOTS_DIR, "sold_by_shipping_type.png"))
    plt.close()

def build_pipelines() -> Tuple[Pipeline, Pipeline]:
    """Create LR and RF pipelines using ColumnTransformer."""
    # Feature groups
    text_features = ["productTitle"]
    numeric_features = ["price", "originalPrice", "discount_percentage"]
    cat_features = ["tagText"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("title_tfidf", TfidfVectorizer(max_features=300, ngram_range=(1,2)), "productTitle"),
            ("num", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), numeric_features),
            ("cat", Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore"))
            ]), cat_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    lr = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", LinearRegression())
    ])

    rf = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=400,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=SEED,
            n_jobs=-1
        ))
    ])

    return lr, rf

def evaluate_and_save(name: str, model: Pipeline, X_test, y_test, y_pred) -> dict:
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    metrics = {"model": name, "MAE": float(mae), "R2": float(r2)}
    return metrics

def main():
    print("Loading & cleaning data...")
    df = load_and_clean(DATA_PATH)

    print("Rows, Cols:", df.shape)
    print(df.head(3))

    # Save EDA plots
    print("Generating EDA plots...")
    save_basic_eda_plots(df)

    # Train/test split
    target = "sold"
    features = ["productTitle", "price", "originalPrice", "discount_percentage", "tagText"]
    X = df[features].copy()
    y = df[target].copy()

    # Drop rows with missing target
    mask = y.notna()
    X, y = X.loc[mask], y.loc[mask]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED
    )

    # Build pipelines
    lr_pipe, rf_pipe = build_pipelines()

    # Fit models
    print("Training Linear Regression...")
    lr_pipe.fit(X_train, y_train)
    print("Training Random Forest...")
    rf_pipe.fit(X_train, y_train)

    # Predict
    y_pred_lr = lr_pipe.predict(X_test)
    y_pred_rf = rf_pipe.predict(X_test)

    # Evaluate
    metrics_lr = evaluate_and_save("LinearRegression", lr_pipe, X_test, y_test, y_pred_lr)
    metrics_rf = evaluate_and_save("RandomForestRegressor", rf_pipe, X_test, y_test, y_pred_rf)

    # Save metrics
    all_metrics = {"LinearRegression": metrics_lr, "RandomForestRegressor": metrics_rf}
    metrics_path = os.path.join(OUT_OUTPUTS_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)

    # Save models
    joblib.dump(lr_pipe, os.path.join(OUT_MODELS_DIR, "linear_regression.joblib"))
    joblib.dump(rf_pipe, os.path.join(OUT_MODELS_DIR, "random_forest.joblib"))

    # Optional: Feature importance (approximate) for RF using permutation or model-based?
    # Since we're using a Pipeline with TF-IDF + OHE, native importances are not trivial.
    # We'll skip detailed importance here to keep runtime and complexity low.

    print("\n=== RUN SUMMARY ===")
    print(f"Train samples: {len(X_train)} | Test samples: {len(X_test)}")
    print(f"Metrics saved -> {metrics_path}")
    print("Models saved -> ./models/")
    print("Plots saved -> ./plots/")
    print("Sample metrics:")
    print(json.dumps(all_metrics, indent=2))

if __name__ == "__main__":
    main()
