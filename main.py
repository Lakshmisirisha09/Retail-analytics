"""
main.py
-------
Master pipeline runner for the Retail Sales Forecasting &
Inventory Optimization System.

Execution order:
  1. Data Preprocessing
  2. Exploratory Data Analysis (EDA)
  3. Feature Engineering
  4. Sales Forecasting (Random Forest)
  5. Inventory Optimization (ROP / Safety Stock / EOQ)

Run with:
  python main.py
"""

import sys
import os
import time

# ── Make sure 'src' is importable regardless of working directory ──────────────
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT_DIR)

from src.data_preprocessing  import preprocess
from src.eda                 import run_eda
from src.feature_engineering import engineer_features
from src.forecasting         import run_forecasting
from src.inventory_optimization import run_inventory_optimization


BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║   Retail Sales Forecasting & Inventory Optimization System   ║
║   ─────────────────────────────────────────────────────────  ║
║   Stack : Python • Pandas • Scikit-learn • Matplotlib        ║
║   Author: Portfolio Project                                   ║
╚══════════════════════════════════════════════════════════════╝
"""


def run_pipeline():
    print(BANNER)
    total_start = time.time()

    # ── Step 1: Preprocessing ─────────────────────────────────────────────────
    t0 = time.time()
    df_clean = preprocess()
    print(f"  ⏱  Preprocessing   : {time.time() - t0:.1f}s\n")

    # ── Step 2: EDA ───────────────────────────────────────────────────────────
    t0 = time.time()
    run_eda(df_clean)
    print(f"  ⏱  EDA             : {time.time() - t0:.1f}s\n")

    # ── Step 3: Feature Engineering ───────────────────────────────────────────
    t0 = time.time()
    df_feat = engineer_features(df_clean)
    print(f"  ⏱  Feature Eng.    : {time.time() - t0:.1f}s\n")

    # ── Step 4: Forecasting ───────────────────────────────────────────────────
    t0 = time.time()
    model, test_preds, future_forecast = run_forecasting(df_feat)
    print(f"  ⏱  Forecasting     : {time.time() - t0:.1f}s\n")

    # ── Step 5: Inventory Optimization ────────────────────────────────────────
    t0 = time.time()
    inventory_report = run_inventory_optimization(df_clean)
    print(f"  ⏱  Inventory Opt.  : {time.time() - t0:.1f}s\n")

    # ── Final summary ─────────────────────────────────────────────────────────
    elapsed = time.time() - total_start
    print("=" * 60)
    print("  ✅  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Total runtime     : {elapsed:.1f}s")
    print(f"  Clean rows        : {len(df_clean):,}")
    print(f"  Feature columns   : {df_feat.shape[1]}")
    print(f"  Test predictions  : {len(test_preds):,} rows")
    print(f"  Future forecast   : {len(future_forecast):,} rows (30 days)")
    print(f"  Inventory SKUs    : {len(inventory_report):,}")

    critical = (inventory_report["alert_level"] == "CRITICAL").sum()
    warning  = (inventory_report["alert_level"] == "WARNING").sum()
    print(f"\n  🔴 Critical alerts : {critical}")
    print(f"  🟡 Warning alerts  : {warning}")
    print()
    print("  Outputs saved to:")
    print("    • outputs/plots/         → all visualisations (12 PNGs)")
    print("    • outputs/predictions/   → test & 30-day forecast CSVs")
    print("    • outputs/reports/       → inventory_report.csv")
    print("    • models/                → forecasting_model.pkl")
    print()
    print("  To launch the Streamlit dashboard:")
    print("    streamlit run app/app.py")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline()
