"""
src/forecasting.py
------------------
Sales forecasting using a Random Forest Regressor.

Pipeline:
  1. Build X (features) and y (target = sales_quantity)
  2. Time-based train / test split (no data leakage)
  3. Train the model
  4. Evaluate: RMSE, MAE, R²
  5. Plot: actual vs predicted on the test set
  6. Save the trained model as models/forecasting_model.pkl
  7. Generate 30-day future forecast per store-product
  8. Save predictions to outputs/predictions/
"""

import os
import pickle
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from src.feature_engineering import get_feature_columns

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR  = os.path.join(ROOT_DIR, "models")
PLOTS_DIR   = os.path.join(ROOT_DIR, "outputs", "plots")
PRED_DIR    = os.path.join(ROOT_DIR, "outputs", "predictions")
for d in [MODELS_DIR, PLOTS_DIR, PRED_DIR]:
    os.makedirs(d, exist_ok=True)

MODEL_PATH  = os.path.join(MODELS_DIR, "forecasting_model.pkl")

# ── Constants ─────────────────────────────────────────────────────────────────
FEATURE_COLS = get_feature_columns()
TARGET_COL   = "sales_quantity"
TEST_CUTOFF  = "2023-07-01"    # everything from July 2023 onward is test set
RANDOM_STATE = 42


# ── 1. Split ──────────────────────────────────────────────────────────────────
def train_test_split_time(df: pd.DataFrame):
    """
    Time-based split: train on historical data, test on recent data.
    This prevents look-ahead bias (unlike random splits).
    """
    train = df[df["date"] < TEST_CUTOFF].copy()
    test  = df[df["date"] >= TEST_CUTOFF].copy()
    print(f"  Train: {len(train):,} rows  (before {TEST_CUTOFF})")
    print(f"  Test : {len(test):,}  rows  (from   {TEST_CUTOFF})")
    return train, test


# ── 2. Train ──────────────────────────────────────────────────────────────────
def train_model(train: pd.DataFrame) -> RandomForestRegressor:
    """Fit a Random Forest on the training set."""
    X_train = train[FEATURE_COLS]
    y_train = train[TARGET_COL]

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=3,
        random_state=RANDOM_STATE,
        n_jobs=-1,             # use all CPU cores
    )
    print("  Training Random Forest … (this may take ~30 s)")
    model.fit(X_train, y_train)
    print("  Training complete.")
    return model


# ── 3. Evaluate ───────────────────────────────────────────────────────────────
def evaluate_model(model: RandomForestRegressor,
                   test: pd.DataFrame) -> pd.DataFrame:
    """Compute RMSE, MAE, R² on the test set."""
    X_test  = test[FEATURE_COLS]
    y_test  = test[TARGET_COL]
    y_pred  = model.predict(X_test).clip(min=0)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)

    print(f"\n  ── Model Evaluation ──────────────────────────")
    print(f"  RMSE : {rmse:.2f} units")
    print(f"  MAE  : {mae:.2f}  units")
    print(f"  R²   : {r2:.4f}")
    print(f"  ─────────────────────────────────────────────")

    test = test.copy()
    test["predicted_sales"] = np.round(y_pred).astype(int)
    return test


# ── 4. Feature importance plot ────────────────────────────────────────────────
def plot_feature_importance(model: RandomForestRegressor):
    """Horizontal bar chart of top-15 feature importances."""
    importances = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    top15       = importances.sort_values(ascending=True).tail(15)

    fig, ax = plt.subplots(figsize=(9, 6), facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    ax.barh(top15.index, top15.values, color="#0288D1", edgecolor="white")
    ax.set_title("Top-15 Feature Importances (Random Forest)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Importance Score")
    ax.grid(axis="x", linestyle="--", linewidth=0.5, color="#E0E0E0")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "07_feature_importance.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] 07_feature_importance.png")


# ── 5. Actual vs Predicted plot ───────────────────────────────────────────────
def plot_actual_vs_predicted(test: pd.DataFrame):
    """Aggregate daily actual vs predicted across all stores/products."""
    daily = (
        test.groupby("date")[["sales_quantity", "predicted_sales"]]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(14, 5), facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    ax.plot(daily["date"], daily["sales_quantity"],
            color="#455A64", linewidth=1.5, label="Actual")
    ax.plot(daily["date"], daily["predicted_sales"],
            color="#E64A19", linewidth=1.5, linestyle="--", label="Predicted")
    ax.set_title("Actual vs Predicted Daily Sales (Test Period)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Date"); ax.set_ylabel("Total Units Sold")
    ax.legend()
    ax.grid(linestyle="--", linewidth=0.5, color="#E0E0E0")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "08_actual_vs_predicted.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] 08_actual_vs_predicted.png")


# ── 6. Save / load model ──────────────────────────────────────────────────────
def save_model(model: RandomForestRegressor):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    print(f"  [SAVED] forecasting_model.pkl")


def load_model() -> RandomForestRegressor:
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


# ── 7. Future forecast (30 days) ──────────────────────────────────────────────
def generate_future_forecast(model: RandomForestRegressor,
                             df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a 30-day ahead forecast for each unique (store_id, product_id) pair
    using the last known lag / rolling values as seed.
    """
    last_date  = df["date"].max()
    future_rows = []

    for (store, product), grp in df.groupby(["store_id", "product_id"]):
        grp = grp.sort_values("date")

        # Use the last row's encoded values as constants
        cat_enc    = grp["category_enc"].iloc[-1]
        store_enc  = grp["store_id_enc"].iloc[-1]
        prod_enc   = grp["product_id_enc"].iloc[-1]
        avg_price  = grp["price"].mean()
        price_dev  = grp["price_deviation"].mean()

        # Seed: last 30 sales values for lag / rolling calculation
        sales_hist = grp["sales_quantity"].values.tolist()

        for i in range(1, 31):
            future_date = last_date + pd.Timedelta(days=i)
            lag_1  = sales_hist[-1]  if len(sales_hist) >= 1  else 0
            lag_7  = sales_hist[-7]  if len(sales_hist) >= 7  else 0
            lag_14 = sales_hist[-14] if len(sales_hist) >= 14 else 0
            lag_30 = sales_hist[-30] if len(sales_hist) >= 30 else 0
            roll7_mean  = np.mean(sales_hist[-7:])  if sales_hist else 0
            roll7_std   = np.std(sales_hist[-7:])   if sales_hist else 0
            roll30_mean = np.mean(sales_hist[-30:]) if sales_hist else 0
            roll30_std  = np.std(sales_hist[-30:])  if sales_hist else 0

            row = {
                "day":               future_date.day,
                "month":             future_date.month,
                "quarter":           future_date.quarter,
                "weekday":           future_date.dayofweek,
                "week_of_year":      future_date.isocalendar().week,
                "is_weekend":        int(future_date.dayofweek >= 5),
                "year":              future_date.year,
                "is_festival_season": int(future_date.month in [10, 11, 12]),
                "lag_1d":            lag_1,
                "lag_7d":            lag_7,
                "lag_14d":           lag_14,
                "lag_30d":           lag_30,
                "rolling_mean_7d":   roll7_mean,
                "rolling_std_7d":    roll7_std,
                "rolling_mean_30d":  roll30_mean,
                "rolling_std_30d":   roll30_std,
                "price":             avg_price,
                "price_deviation":   price_dev,
                "store_id_enc":      store_enc,
                "product_id_enc":    prod_enc,
                "category_enc":      cat_enc,
            }

            X_future = pd.DataFrame([row])[FEATURE_COLS]
            pred     = max(0, int(round(model.predict(X_future)[0])))
            sales_hist.append(pred)   # feed prediction back as next lag

            future_rows.append({
                "date":             future_date,
                "store_id":         store,
                "product_id":       product,
                "predicted_sales":  pred,
            })

    future_df = pd.DataFrame(future_rows)
    return future_df


def plot_future_forecast(future_df: pd.DataFrame, df: pd.DataFrame):
    """Plot aggregated 30-day forecast vs recent historical sales."""
    # Last 60 days historical aggregate
    recent = (
        df[df["date"] >= df["date"].max() - pd.Timedelta(days=60)]
        .groupby("date")["sales_quantity"].sum()
        .reset_index()
    )
    fcast  = future_df.groupby("date")["predicted_sales"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(14, 5), facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    ax.plot(recent["date"], recent["sales_quantity"],
            color="#0288D1", linewidth=2, label="Historical (last 60d)")
    ax.plot(fcast["date"], fcast["predicted_sales"],
            color="#E64A19", linewidth=2, linestyle="--",
            marker="o", markersize=4, label="30-day Forecast")
    ax.axvline(x=df["date"].max(), color="gray", linestyle=":", linewidth=1.2)
    ax.set_title("30-Day Sales Forecast (All Stores & Products)",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Date"); ax.set_ylabel("Total Units Sold")
    ax.legend()
    ax.grid(linestyle="--", linewidth=0.5, color="#E0E0E0")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "09_future_forecast.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] 09_future_forecast.png")


# ── Master function ────────────────────────────────────────────────────────────
def run_forecasting(df: pd.DataFrame) -> tuple:
    """
    Full forecasting pipeline.
    Returns (trained_model, test_with_predictions, future_forecast_df).
    """
    print("\n" + "=" * 55)
    print("  SALES FORECASTING")
    print("=" * 55)

    # 1. Split
    train, test = train_test_split_time(df)

    # 2. Train
    model = train_model(train)

    # 3. Evaluate
    test = evaluate_model(model, test)

    # 4. Plots
    plot_feature_importance(model)
    plot_actual_vs_predicted(test)

    # 5. Save model
    save_model(model)

    # 6. Future forecast
    print("\n  Generating 30-day future forecast …")
    future_df = generate_future_forecast(model, df)
    plot_future_forecast(future_df, df)

    # 7. Save predictions
    test_path   = os.path.join(PRED_DIR, "test_predictions.csv")
    future_path = os.path.join(PRED_DIR, "future_forecast_30d.csv")
    test.to_csv(test_path, index=False)
    future_df.to_csv(future_path, index=False)
    print(f"  [SAVED] test_predictions.csv")
    print(f"  [SAVED] future_forecast_30d.csv")

    print(f"\n[OK] Forecasting complete.")
    print("=" * 55 + "\n")
    return model, test, future_df


# ── Direct run ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import preprocess
    from src.feature_engineering import engineer_features
    df_feat = engineer_features(preprocess())
    run_forecasting(df_feat)
