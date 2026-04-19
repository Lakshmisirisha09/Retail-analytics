"""
src/data_preprocessing.py
--------------------------
Handles all data loading and cleaning steps:
  1. Load the raw CSV
  2. Parse & validate dates
  3. Handle missing values
  4. Remove obvious outliers
  5. Sort chronologically
  6. Return a clean DataFrame ready for EDA / feature engineering
"""

import os
import pandas as pd
import numpy as np


# ── Path helpers ───────────────────────────────────────────────────────────────
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT_DIR, "data", "retail_sales_data.csv")


def load_data(filepath: str = DATA_PATH) -> pd.DataFrame:
    """Load raw CSV and return a DataFrame."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at {filepath}.\n"
            "Run  python data/generate_data.py  first."
        )
    df = pd.read_csv(filepath)
    print(f"[INFO] Loaded dataset  →  {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert 'date' column to datetime and validate."""
    df["date"] = pd.to_datetime(df["date"], errors="coerce")

    # Drop rows where the date couldn't be parsed
    bad_dates = df["date"].isna().sum()
    if bad_dates > 0:
        print(f"[WARN] Dropped {bad_dates} rows with unparseable dates.")
        df = df.dropna(subset=["date"])

    return df


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Strategy:
    - Numeric columns  → fill with column median
    - Categorical cols → fill with mode (most frequent value)
    """
    numeric_cols     = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    missing_before = df.isnull().sum().sum()

    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col].fillna(median_val, inplace=True)
            print(f"[INFO] Filled '{col}' missing values with median ({median_val:.2f})")

    for col in categorical_cols:
        if df[col].isnull().any():
            mode_val = df[col].mode()[0]
            df[col].fillna(mode_val, inplace=True)
            print(f"[INFO] Filled '{col}' missing values with mode ('{mode_val}')")

    missing_after = df.isnull().sum().sum()
    print(f"[INFO] Missing values: {missing_before} → {missing_after}")
    return df


def remove_outliers(df: pd.DataFrame, col: str = "sales_quantity",
                    z_thresh: float = 4.0) -> pd.DataFrame:
    """
    Remove extreme outliers using Z-score on a specified numeric column.
    A threshold of 4.0 keeps festival spikes but removes data errors.
    """
    from scipy.stats import zscore   # lazy import — only needed here

    z_scores = np.abs(zscore(df[col].astype(float)))
    before   = len(df)
    df       = df[z_scores < z_thresh].copy()
    removed  = before - len(df)
    print(f"[INFO] Outlier removal on '{col}': dropped {removed} rows "
          f"(z-threshold = {z_thresh})")
    return df


def sort_data(df: pd.DataFrame) -> pd.DataFrame:
    """Sort by store, product, then date for time-series consistency."""
    df = df.sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)
    return df


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add revenue column (if missing) and stock-out flag."""
    if "revenue" not in df.columns:
        df["revenue"] = (df["sales_quantity"] * df["price"]).round(2)

    # Binary flag: 1 when inventory hit zero (stock-out event)
    df["stockout_flag"] = (df["inventory_level"] == 0).astype(int)
    return df


def preprocess(filepath: str = DATA_PATH) -> pd.DataFrame:
    """
    Full preprocessing pipeline.
    Returns a clean DataFrame ready for feature engineering.
    """
    print("\n" + "=" * 55)
    print("  DATA PREPROCESSING")
    print("=" * 55)

    df = load_data(filepath)
    df = parse_dates(df)
    df = handle_missing_values(df)
    df = remove_outliers(df)
    df = sort_data(df)
    df = add_derived_columns(df)

    print(f"\n[OK] Preprocessing complete — {df.shape[0]:,} clean rows remain.")
    print("=" * 55 + "\n")
    return df


# ── Quick sanity check (run file directly) ────────────────────────────────────
if __name__ == "__main__":
    clean = preprocess()
    print(clean.head())
    print("\nDtypes:\n", clean.dtypes)
