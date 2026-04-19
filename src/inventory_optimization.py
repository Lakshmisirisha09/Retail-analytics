"""
src/inventory_optimization.py
------------------------------
Implements classic inventory management formulas to generate
actionable reorder alerts and recommended stock levels.

Key formulas used:
──────────────────────────────────────────────────────────────────
  Average Demand (D_avg)  = mean daily sales over the last 30 days
  Demand Std Dev (σ)      = std dev of daily sales over last 30 days
  Lead Time (L)           = days to receive a replenishment order
  Service Level (z)       = z-score for desired service level (e.g. 95%)

  Safety Stock  (SS) = z × σ × √L
  Reorder Point (ROP) = (D_avg × L) + SS
  Economic Order Qty (EOQ) = √(2 × D_avg × 365 × ordering_cost / holding_cost)
──────────────────────────────────────────────────────────────────

Output:
  - outputs/reports/inventory_report.csv
  - outputs/plots/10_reorder_alerts.png
  - outputs/plots/11_eoq_by_category.png
  - outputs/plots/12_safety_stock_vs_inventory.png
"""

import os
import warnings
import math
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR    = os.path.join(ROOT_DIR, "outputs", "plots")
REPORTS_DIR  = os.path.join(ROOT_DIR, "outputs", "reports")
for d in [PLOTS_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Business Parameters ───────────────────────────────────────────────────────
# These would come from the ERP / procurement system in a real setting.
LEAD_TIME_DAYS  = {
    "Electronics":    7,
    "Clothing":       5,
    "Groceries":      2,
    "Home & Kitchen": 6,
    "Sports":         4,
}
SERVICE_LEVEL_Z = 1.65    # 95 % service level
ORDERING_COST   = 500     # ₹ per order (fixed cost)
HOLDING_COST_RATE = 0.20  # 20 % of unit price per year


def compute_demand_stats(df: pd.DataFrame,
                         lookback_days: int = 30) -> pd.DataFrame:
    """
    Calculate per-store-product demand statistics over the last
    `lookback_days` days of data.
    """
    cutoff = df["date"].max() - pd.Timedelta(days=lookback_days)
    recent = df[df["date"] > cutoff].copy()

    stats = (
        recent.groupby(["store_id", "product_id", "category"])
        .agg(
            avg_daily_demand  = ("sales_quantity", "mean"),
            std_daily_demand  = ("sales_quantity", "std"),
            avg_price         = ("price", "mean"),
            avg_inventory     = ("inventory_level", "mean"),
            total_stockouts   = ("stockout_flag", "sum"),
            days_of_data      = ("sales_quantity", "count"),
        )
        .reset_index()
    )

    # Fill NaN std (single-day products) with 0
    stats["std_daily_demand"] = stats["std_daily_demand"].fillna(0)
    return stats


def compute_safety_stock(stats: pd.DataFrame) -> pd.DataFrame:
    """Safety Stock = z × σ × √L"""
    stats["lead_time"] = stats["category"].map(LEAD_TIME_DAYS)
    stats["safety_stock"] = (
        SERVICE_LEVEL_Z
        * stats["std_daily_demand"]
        * np.sqrt(stats["lead_time"])
    ).round(1)
    return stats


def compute_reorder_point(stats: pd.DataFrame) -> pd.DataFrame:
    """ROP = (D_avg × L) + Safety Stock"""
    stats["reorder_point"] = (
        stats["avg_daily_demand"] * stats["lead_time"]
        + stats["safety_stock"]
    ).round(1)
    return stats


def compute_eoq(stats: pd.DataFrame) -> pd.DataFrame:
    """
    Economic Order Quantity = √(2 × D_annual × ordering_cost / holding_cost_per_unit)
    Tells us the optimal batch size to order each time.
    """
    annual_demand      = stats["avg_daily_demand"] * 365
    holding_cost_unit  = stats["avg_price"] * HOLDING_COST_RATE

    # Avoid division by zero
    holding_cost_unit  = holding_cost_unit.replace(0, 0.01)

    stats["eoq"] = np.sqrt(
        (2 * annual_demand * ORDERING_COST) / holding_cost_unit
    ).round(0)
    return stats


def generate_alerts(stats: pd.DataFrame) -> pd.DataFrame:
    """
    Compare current average inventory to the reorder point.
    Generate a priority alert level:
      🔴 CRITICAL  — inventory <= safety_stock      (order NOW)
      🟡 WARNING   — inventory <= reorder_point     (order soon)
      🟢 OK        — inventory >  reorder_point
    """
    def alert_level(row):
        inv = row["avg_inventory"]
        if inv <= row["safety_stock"]:
            return "CRITICAL"
        elif inv <= row["reorder_point"]:
            return "WARNING"
        else:
            return "OK"

    stats["alert_level"]     = stats.apply(alert_level, axis=1)
    stats["units_to_order"]  = (
        stats["reorder_point"] - stats["avg_inventory"]
    ).clip(lower=0).round(0)

    # Recommended order = EOQ when triggered, else 0
    stats["recommended_order"] = np.where(
        stats["alert_level"] != "OK",
        stats["eoq"],
        0
    )
    return stats


def build_inventory_report(stats: pd.DataFrame) -> pd.DataFrame:
    """Select and round columns for the final report."""
    report_cols = [
        "store_id", "product_id", "category",
        "avg_daily_demand", "std_daily_demand", "avg_price",
        "lead_time", "safety_stock", "reorder_point",
        "eoq", "avg_inventory", "total_stockouts",
        "alert_level", "units_to_order", "recommended_order",
    ]
    report = stats[report_cols].copy()
    for col in ["avg_daily_demand", "std_daily_demand", "avg_price",
                "avg_inventory"]:
        report[col] = report[col].round(2)
    return report


# ── Visualizations ────────────────────────────────────────────────────────────

def plot_reorder_alerts(report: pd.DataFrame):
    """Stacked bar: number of CRITICAL / WARNING / OK items per store."""
    alert_map   = {"CRITICAL": "#E53935", "WARNING": "#FFC107", "OK": "#43A047"}
    pivot       = (
        report.groupby(["store_id", "alert_level"])
        .size()
        .unstack("alert_level")
        .fillna(0)
    )
    # Ensure all columns present
    for lvl in ["CRITICAL", "WARNING", "OK"]:
        if lvl not in pivot.columns:
            pivot[lvl] = 0
    pivot = pivot[["CRITICAL", "WARNING", "OK"]]

    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    pivot.plot(kind="bar", stacked=True, ax=ax,
               color=[alert_map[c] for c in pivot.columns],
               edgecolor="white")
    ax.set_title("Inventory Alert Levels by Store", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Store ID"); ax.set_ylabel("Number of Products")
    ax.legend(title="Alert Level")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#E0E0E0")
    plt.xticks(rotation=0)
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "10_reorder_alerts.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] 10_reorder_alerts.png")


def plot_eoq_by_category(report: pd.DataFrame):
    """Box plot of EOQ distribution by category."""
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")
    cats   = report["category"].unique()
    data   = [report[report["category"] == c]["eoq"].values for c in cats]
    bp     = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops=dict(color="white", linewidth=2))
    colors = sns.color_palette("Set2", len(cats))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
    ax.set_xticks(range(1, len(cats) + 1))
    ax.set_xticklabels(cats, rotation=20)
    ax.set_title("Economic Order Quantity (EOQ) Distribution by Category",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("EOQ (Units)")
    ax.grid(axis="y", linestyle="--", linewidth=0.5, color="#E0E0E0")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "11_eoq_by_category.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] 11_eoq_by_category.png")


def plot_safety_stock_vs_inventory(report: pd.DataFrame):
    """
    Scatter: current average inventory vs safety stock level.
    Points BELOW the diagonal are at risk (inventory < safety stock).
    """
    fig, ax = plt.subplots(figsize=(9, 7), facecolor="#F8F9FA")
    ax.set_facecolor("#F8F9FA")

    color_map = {"CRITICAL": "#E53935", "WARNING": "#FFC107", "OK": "#43A047"}
    for level, grp in report.groupby("alert_level"):
        ax.scatter(grp["safety_stock"], grp["avg_inventory"],
                   label=level, color=color_map[level],
                   alpha=0.7, edgecolors="white", s=60)

    # Diagonal = safety stock == inventory
    max_val = max(report["safety_stock"].max(), report["avg_inventory"].max())
    ax.plot([0, max_val], [0, max_val], "k--", linewidth=1, label="Threshold line")

    ax.set_title("Avg Inventory vs Safety Stock Level",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Safety Stock (Units)"); ax.set_ylabel("Avg Inventory (Units)")
    ax.legend()
    ax.grid(linestyle="--", linewidth=0.5, color="#E0E0E0")
    fig.tight_layout()
    path = os.path.join(PLOTS_DIR, "12_safety_stock_vs_inventory.png")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  [SAVED] 12_safety_stock_vs_inventory.png")


# ── Master function ────────────────────────────────────────────────────────────
def run_inventory_optimization(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full inventory optimization pipeline.
    Returns the inventory report DataFrame.
    """
    print("\n" + "=" * 55)
    print("  INVENTORY OPTIMIZATION")
    print("=" * 55)

    print("  Computing demand statistics (last 30 days) …")
    stats = compute_demand_stats(df)
    stats = compute_safety_stock(stats)
    stats = compute_reorder_point(stats)
    stats = compute_eoq(stats)
    stats = generate_alerts(stats)
    report = build_inventory_report(stats)

    # ── Summary ───────────────────────────────────────────────────────────────
    critical = (report["alert_level"] == "CRITICAL").sum()
    warning  = (report["alert_level"] == "WARNING").sum()
    ok       = (report["alert_level"] == "OK").sum()
    print(f"\n  ── Inventory Summary ─────────────────────────")
    print(f"  🔴 CRITICAL (order NOW) : {critical:4d} items")
    print(f"  🟡 WARNING  (order soon): {warning:4d} items")
    print(f"  🟢 OK                   : {ok:4d} items")
    print(f"  Total SKUs analysed     : {len(report):4d}")
    print(f"  ─────────────────────────────────────────────")

    # ── Save report ───────────────────────────────────────────────────────────
    report_path = os.path.join(REPORTS_DIR, "inventory_report.csv")
    report.to_csv(report_path, index=False)
    print(f"\n  [SAVED] inventory_report.csv")

    # ── Plots ─────────────────────────────────────────────────────────────────
    plot_reorder_alerts(report)
    plot_eoq_by_category(report)
    plot_safety_stock_vs_inventory(report)

    print(f"\n[OK] Inventory optimization complete.")
    print("=" * 55 + "\n")
    return report


# ── Direct run ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_preprocessing import preprocess
    df = preprocess()
    run_inventory_optimization(df)
