"""
src/feature_engineering.py
---------------------------
Transforms the clean DataFrame into a ML-ready feature matrix by adding:

  • Calendar features  : day, month, quarter, weekday, is_weekend, week_of_year
  • Lag features       : previous 1, 7, 14, 30 days' sales per store-product
  • Rolling statistics : 7-day and 30-day rolling mean & std
  • Price features     : price deviation from category mean
  • Categorical encode : label-encode store, product, category
  • Target variable    : sales_quantity (untouched — used by model)
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract date parts from the 'date' column."""
    df["day"]          = df["date"].dt.day
    df["month"]        = df["date"].dt.month
    df["quarter"]      = df["date"].dt.quarter
    df["weekday"]      = df["date"].dt.dayofweek          # 0 = Monday
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"]   = (df["weekday"] >= 5).astype(int)
    df["year"]         = df["date"].dt.year

    # Month-based festival flag (Oct–Dec = peak season in India)
    df["is_festival_season"] = df["month"].isin([10, 11, 12]).astype(int)

    print("  [FE] Calendar features added.")
    return df


def add_lag_features(df: pd.DataFrame,
                     lags: list = [1, 7, 14, 30]) -> pd.DataFrame:
    """
    For each store-product group, add lagged sales columns.
    Lags capture auto-correlation in the time series.
    """
    # Sort so shift() works correctly within each group
    df = df.sort_values(["store_id", "product_id", "date"])

    group = df.groupby(["store_id", "product_id"])["sales_quantity"]

    for lag in lags:
        col_name      = f"lag_{lag}d"
        df[col_name]  = group.shift(lag)

    print(f"  [FE] Lag features added: {[f'lag_{l}d' for l in lags]}")
    return df


def add_rolling_features(df: pd.DataFrame,
                         windows: list = [7, 30]) -> pd.DataFrame:
    """
    Rolling mean and std of sales_quantity per store-product.
    Captures recent trend and volatility.
    """
    df = df.sort_values(["store_id", "product_id", "date"])
    group = df.groupby(["store_id", "product_id"])["sales_quantity"]

    for w in windows:
        # min_periods=1 avoids NaN at the start of each series
        df[f"rolling_mean_{w}d"] = (
            group.transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
        )
        df[f"rolling_std_{w}d"] = (
            group.transform(lambda x: x.shift(1).rolling(w, min_periods=1).std().fillna(0))
        )

    print(f"  [FE] Rolling features added for windows: {windows}")
    return df


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute each product's price relative to its category average.
    Negative values → cheaper than average (may drive higher sales).
    """
    cat_avg_price = df.groupby("category")["price"].transform("mean")
    df["price_deviation"] = (df["price"] - cat_avg_price).round(4)

    print("  [FE] Price deviation feature added.")
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode store_id, product_id, and category."""
    le = LabelEncoder()
    for col in ["store_id", "product_id", "category"]:
        df[f"{col}_enc"] = le.fit_transform(df[col].astype(str))

    print("  [FE] Categorical columns label-encoded.")
    return df


def drop_na_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows where lag features are NaN.
    These occur at the beginning of each store-product series.
    """
    lag_cols = [c for c in df.columns if c.startswith("lag_")]
    before   = len(df)
    df       = df.dropna(subset=lag_cols).reset_index(drop=True)
    print(f"  [FE] Dropped {before - len(df):,} rows with NaN lag values.")
    return df


def get_feature_columns() -> list:
    """Return the exact list of feature column names used in modelling."""
    calendar = ["day", "month", "quarter", "weekday", "week_of_year",
                "is_weekend", "year", "is_festival_season"]
    lags     = ["lag_1d", "lag_7d", "lag_14d", "lag_30d"]
    rolling  = ["rolling_mean_7d", "rolling_std_7d",
                "rolling_mean_30d", "rolling_std_30d"]
    price    = ["price", "price_deviation"]
    encoded  = ["store_id_enc", "product_id_enc", "category_enc"]
    return calendar + lags + rolling + price + encoded


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature engineering pipeline.
    Returns the enriched DataFrame with all new columns.
    """
    print("\n" + "=" * 55)
    print("  FEATURE ENGINEERING")
    print("=" * 55)

    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_price_features(df)
    df = encode_categoricals(df)
    df = drop_na_rows(df)

    feature_cols = get_feature_columns()
    print(f"\n  Total features for model: {len(feature_cols)}")
    print(f"  Final dataset shape     : {df.shape}")
    print(f"\n[OK] Feature engineering complete.")
    print("=" * 55 + "\n")
    return df


# ── Direct run ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import preprocess
    df_clean = preprocess()
    df_feat  = engineer_features(df_clean)
    print(df_feat[get_feature_columns()].head())
