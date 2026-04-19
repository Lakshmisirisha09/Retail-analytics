"""
src/eda.py
----------
Exploratory Data Analysis (EDA) module.

Generates and saves the following plots to outputs/plots/:
  1. Overall daily sales trend
  2. Category-wise monthly sales
  3. Store-wise total revenue comparison
  4. Day-of-week sales pattern
  5. Correlation heatmap
  6. Stock-out frequency by category

All figures are saved as PNG files — no interactive display required.
"""

import os
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")          # non-interactive backend (safe for all environments)
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(ROOT_DIR, "outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ── Style ─────────────────────────────────────────────────────────────────────
PALETTE   = "Set2"
BG_COLOR  = "#F8F9FA"
GRID_CLR  = "#E0E0E0"

def _save(fig: plt.Figure, filename: str):
    """Save figure and close it to free memory."""
    path = os.path.join(PLOTS_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches="tight", facecolor=BG_COLOR)
    plt.close(fig)
    print(f"  [SAVED] {filename}")


def plot_sales_trend(df: pd.DataFrame):
    """1 — Overall daily total-sales trend with a 7-day rolling average."""
    daily = df.groupby("date")["sales_quantity"].sum().reset_index()
    daily["rolling_7d"] = daily["sales_quantity"].rolling(7).mean()

    fig, ax = plt.subplots(figsize=(14, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)

    ax.plot(daily["date"], daily["sales_quantity"],
            color="#B0BEC5", linewidth=0.8, alpha=0.6, label="Daily Sales")
    ax.plot(daily["date"], daily["rolling_7d"],
            color="#0288D1", linewidth=2.2, label="7-day Rolling Avg")

    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30)

    ax.set_title("Overall Daily Sales Trend (2021–2023)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Date"); ax.set_ylabel("Total Units Sold")
    ax.legend(); ax.grid(color=GRID_CLR, linestyle="--", linewidth=0.5)
    fig.tight_layout()
    _save(fig, "01_sales_trend.png")


def plot_category_sales(df: pd.DataFrame):
    """2 — Category-wise monthly revenue heatmap."""
    df["year_month"] = df["date"].dt.to_period("M").astype(str)
    pivot = (
        df.groupby(["year_month", "category"])["revenue"]
        .sum()
        .unstack("category")
        .fillna(0)
    )
    # Keep last 24 months to keep the chart readable
    pivot = pivot.tail(24)

    fig, ax = plt.subplots(figsize=(16, 5), facecolor=BG_COLOR)
    sns.heatmap(pivot.T, ax=ax, cmap="YlOrRd", fmt=".0f",
                linewidths=0.4, linecolor="#EEEEEE",
                cbar_kws={"label": "Revenue (₹)"})
    ax.set_title("Category-wise Monthly Revenue Heatmap", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Month"); ax.set_ylabel("Category")
    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    _save(fig, "02_category_revenue_heatmap.png")


def plot_store_comparison(df: pd.DataFrame):
    """3 — Store-wise total revenue bar chart."""
    store_rev = (
        df.groupby("store_id")["revenue"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    store_rev["revenue_M"] = store_rev["revenue"] / 1e6   # convert to millions

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    colors = sns.color_palette(PALETTE, len(store_rev))
    bars = ax.bar(store_rev["store_id"], store_rev["revenue_M"], color=colors, edgecolor="white")

    # Annotate each bar with its value
    for bar, val in zip(bars, store_rev["revenue_M"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                f"₹{val:.1f}M", ha="center", va="bottom", fontsize=10, fontweight="bold")

    ax.set_title("Store-wise Total Revenue (2021–2023)", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Store ID"); ax.set_ylabel("Total Revenue (₹ Millions)")
    ax.grid(axis="y", color=GRID_CLR, linestyle="--", linewidth=0.5)
    fig.tight_layout()
    _save(fig, "03_store_revenue_comparison.png")


def plot_weekday_pattern(df: pd.DataFrame):
    """4 — Average sales by day of week."""
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    df["weekday"] = pd.Categorical(
        df["date"].dt.day_name(), categories=day_order, ordered=True
    )
    dow_avg = df.groupby("weekday", observed=True)["sales_quantity"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    colors = ["#FF7043" if d in ["Saturday", "Sunday"] else "#42A5F5" for d in dow_avg["weekday"]]
    bars = ax.bar(dow_avg["weekday"], dow_avg["sales_quantity"], color=colors, edgecolor="white")

    ax.set_title("Average Sales by Day of Week", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Day"); ax.set_ylabel("Avg Units Sold")
    ax.grid(axis="y", color=GRID_CLR, linestyle="--", linewidth=0.5)
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor="#42A5F5", label="Weekday"),
                       Patch(facecolor="#FF7043", label="Weekend")]
    ax.legend(handles=legend_elements)
    plt.xticks(rotation=20)
    fig.tight_layout()
    _save(fig, "04_weekday_sales_pattern.png")


def plot_correlation_heatmap(df: pd.DataFrame):
    """5 — Correlation heatmap of numeric features."""
    num_df = df[["sales_quantity", "price", "inventory_level", "revenue", "stockout_flag"]].copy()

    fig, ax = plt.subplots(figsize=(8, 6), facecolor=BG_COLOR)
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))   # upper triangle mask
    sns.heatmap(num_df.corr(), ax=ax, mask=mask, annot=True, fmt=".2f",
                cmap="coolwarm", center=0, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold", pad=12)
    fig.tight_layout()
    _save(fig, "05_correlation_heatmap.png")


def plot_stockout_frequency(df: pd.DataFrame):
    """6 — Stock-out event frequency by category."""
    stockout = (
        df[df["stockout_flag"] == 1]
        .groupby("category")
        .size()
        .sort_values(ascending=True)
        .reset_index(name="stockout_count")
    )

    fig, ax = plt.subplots(figsize=(9, 5), facecolor=BG_COLOR)
    ax.set_facecolor(BG_COLOR)
    bars = ax.barh(stockout["category"], stockout["stockout_count"],
                   color=sns.color_palette("Reds_r", len(stockout)), edgecolor="white")

    for bar, val in zip(bars, stockout["stockout_count"]):
        ax.text(val + 5, bar.get_y() + bar.get_height() / 2,
                str(val), va="center", fontsize=10, fontweight="bold")

    ax.set_title("Stock-out Events by Category", fontsize=14, fontweight="bold", pad=12)
    ax.set_xlabel("Number of Stock-out Days"); ax.set_ylabel("Category")
    ax.grid(axis="x", color=GRID_CLR, linestyle="--", linewidth=0.5)
    fig.tight_layout()
    _save(fig, "06_stockout_frequency.png")


def run_eda(df: pd.DataFrame):
    """Execute all EDA plots."""
    print("\n" + "=" * 55)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 55)
    print(f"  Dataset: {df.shape[0]:,} rows × {df.shape[1]} cols")
    print(f"  Date range: {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Stores: {df['store_id'].nunique()}  |  "
          f"Products: {df['product_id'].nunique()}  |  "
          f"Categories: {df['category'].nunique()}")
    print(f"\n  Generating plots → {PLOTS_DIR}")

    plot_sales_trend(df)
    plot_category_sales(df)
    plot_store_comparison(df)
    plot_weekday_pattern(df)
    plot_correlation_heatmap(df)
    plot_stockout_frequency(df)

    print(f"\n[OK] EDA complete — 6 plots saved.")
    print("=" * 55 + "\n")


# ── Direct run ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import preprocess
    run_eda(preprocess())
