"""
generate_data.py
----------------
Generates a realistic synthetic retail sales dataset and saves it to
retail_sales_data.csv. Run this script once before the main pipeline.

Features included:
- Weekly & monthly seasonality
- Festival/holiday demand spikes
- Random demand fluctuations
- Stock-out situations (inventory = 0)
- Multiple stores, products, and categories
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)
random.seed(42)

# ── Configuration ─────────────────────────────────────────────────────────────
START_DATE   = "2021-01-01"
END_DATE     = "2023-12-31"
STORE_IDS    = [f"S{str(i).zfill(3)}" for i in range(1, 6)]   # S001 – S005
CATEGORIES   = ["Electronics", "Clothing", "Groceries", "Home & Kitchen", "Sports"]

# Products per category (product_id, base_price)
PRODUCTS = {
    "Electronics":    [("P001", 299.99), ("P002", 499.99), ("P003", 149.99)],
    "Clothing":       [("P004",  49.99), ("P005",  79.99), ("P006",  29.99)],
    "Groceries":      [("P007",   5.99), ("P008",  12.99), ("P009",   8.49)],
    "Home & Kitchen": [("P010",  89.99), ("P011",  34.99), ("P012", 199.99)],
    "Sports":         [("P013",  59.99), ("P014", 119.99), ("P015",  24.99)],
}

# Festival months → demand multiplier  (India-centric calendar)
FESTIVAL_MONTHS = {10: 1.8, 11: 1.6, 12: 1.5, 8: 1.3, 3: 1.2}

# Category base demand (units / day)
CATEGORY_BASE_DEMAND = {
    "Electronics":    10,
    "Clothing":       25,
    "Groceries":      80,
    "Home & Kitchen": 15,
    "Sports":         20,
}


def weekly_seasonality(day_of_week: int) -> float:
    """Sales are higher on weekends (0=Mon … 6=Sun)."""
    factors = [0.85, 0.80, 0.90, 1.00, 1.15, 1.35, 1.25]
    return factors[day_of_week]


def monthly_seasonality(month: int) -> float:
    """Mild monthly pattern (Jan dip, mid-year steady, Q4 surge)."""
    factors = {1: 0.80, 2: 0.85, 3: 1.00, 4: 0.95, 5: 1.00,
               6: 1.05, 7: 1.00, 8: 1.10, 9: 1.05,
               10: 1.30, 11: 1.25, 12: 1.40}
    return factors.get(month, 1.0)


def generate_dataset() -> pd.DataFrame:
    """Build the full synthetic dataset row by row."""
    dates = pd.date_range(start=START_DATE, end=END_DATE, freq="D")
    records = []

    for date in dates:
        dow   = date.dayofweek
        month = date.month

        for store_id in STORE_IDS:
            for category, products in PRODUCTS.items():
                for product_id, base_price in products:
                    base_demand = CATEGORY_BASE_DEMAND[category]

                    # ── Demand signal ──────────────────────────────────────────
                    demand = (
                        base_demand
                        * weekly_seasonality(dow)
                        * monthly_seasonality(month)
                        * FESTIVAL_MONTHS.get(month, 1.0)
                        * np.random.uniform(0.75, 1.25)   # random noise
                    )

                    # Occasional demand spike (flash sale / viral trend)
                    if random.random() < 0.03:
                        demand *= random.uniform(2.0, 3.5)

                    sales_quantity = max(0, int(round(demand)))

                    # ── Price variation ───────────────────────────────────────
                    price = round(base_price * np.random.uniform(0.92, 1.08), 2)

                    # ── Inventory level ───────────────────────────────────────
                    # Normally well-stocked; occasionally hits 0 (stock-out)
                    if random.random() < 0.05:           # 5 % stock-out chance
                        inventory_level = 0
                        sales_quantity  = 0              # can't sell what you don't have
                    else:
                        # Random inventory between 1× and 4× daily demand
                        inventory_level = random.randint(
                            max(1, sales_quantity),
                            max(1, sales_quantity * 4)
                        )

                    records.append({
                        "date":            date,
                        "store_id":        store_id,
                        "product_id":      product_id,
                        "category":        category,
                        "sales_quantity":  sales_quantity,
                        "price":           price,
                        "inventory_level": inventory_level,
                        "revenue":         round(sales_quantity * price, 2),
                    })

    df = pd.DataFrame(records)
    df.sort_values(["date", "store_id", "product_id"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


if __name__ == "__main__":
    print("⏳  Generating synthetic retail dataset …")
    df = generate_dataset()

    out_path = os.path.join(os.path.dirname(__file__), "retail_sales_data.csv")
    df.to_csv(out_path, index=False)

    print(f"✅  Dataset saved  →  {out_path}")
    print(f"    Shape          :  {df.shape}")
    print(f"    Date range     :  {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"    Total revenue  :  ₹{df['revenue'].sum():,.2f}")
