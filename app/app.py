"""
app/app.py
----------
Streamlit dashboard for the Retail Sales Forecasting &
Inventory Optimization System.

Run with:
    streamlit run app/app.py

Sections:
  📊  Overview     — KPI cards + revenue summary
  📈  Sales Trends — historical & 30-day forecast charts
  🤖  Forecast     — model results, actual vs predicted
  📦  Inventory    — ROP / safety stock alerts
  📋  Data Tables  — raw data explorer
"""

import os
import sys
import warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
APP_DIR  = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
sys.path.insert(0, ROOT_DIR)

DATA_PATH       = os.path.join(ROOT_DIR, "data",    "retail_sales_data.csv")
TEST_PRED_PATH  = os.path.join(ROOT_DIR, "outputs", "predictions", "test_predictions.csv")
FUTURE_PATH     = os.path.join(ROOT_DIR, "outputs", "predictions", "future_forecast_30d.csv")
INVENTORY_PATH  = os.path.join(ROOT_DIR, "outputs", "reports",     "inventory_report.csv")
PLOTS_DIR       = os.path.join(ROOT_DIR, "outputs", "plots")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Retail Analytics Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Main background */
    .main { background-color: #F0F2F6; }

    /* KPI card */
    .kpi-card {
        background: white;
        border-radius: 12px;
        padding: 20px 24px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
        border-left: 5px solid #0288D1;
        margin-bottom: 10px;
    }
    .kpi-title  { font-size: 13px; color: #666; margin-bottom: 4px; font-weight: 600; }
    .kpi-value  { font-size: 28px; font-weight: 700; color: #1A237E; }
    .kpi-delta  { font-size: 13px; color: #43A047; margin-top: 4px; }

    /* Alert badges */
    .badge-critical { background:#FFEBEE; color:#C62828; padding:4px 10px;
                      border-radius:20px; font-weight:700; font-size:13px; }
    .badge-warning  { background:#FFF8E1; color:#F57F17; padding:4px 10px;
                      border-radius:20px; font-weight:700; font-size:13px; }
    .badge-ok       { background:#E8F5E9; color:#2E7D32; padding:4px 10px;
                      border-radius:20px; font-weight:700; font-size:13px; }

    /* Section header */
    .section-header {
        font-size: 20px; font-weight: 700; color: #1A237E;
        border-bottom: 2px solid #0288D1;
        padding-bottom: 6px; margin-bottom: 16px;
    }

    /* Sidebar */
    .css-1d391kg { background-color: #1A237E; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# DATA LOADING  (cached so Streamlit doesn't reload on every interaction)
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_raw():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    return df

@st.cache_data
def load_test_predictions():
    if not os.path.exists(TEST_PRED_PATH):
        return pd.DataFrame()
    df = pd.read_csv(TEST_PRED_PATH, parse_dates=["date"])
    return df

@st.cache_data
def load_future_forecast():
    if not os.path.exists(FUTURE_PATH):
        return pd.DataFrame()
    df = pd.read_csv(FUTURE_PATH, parse_dates=["date"])
    return df

@st.cache_data
def load_inventory():
    if not os.path.exists(INVENTORY_PATH):
        return pd.DataFrame()
    return pd.read_csv(INVENTORY_PATH)


# ── Load everything ───────────────────────────────────────────────────────────
df        = load_raw()
test_pred = load_test_predictions()
future_df = load_future_forecast()
inv_df    = load_inventory()


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR  — Filters
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/shopping-cart.png", width=60)
    st.title("🛒 Retail Analytics")
    st.markdown("**Forecasting & Inventory System**")
    st.markdown("---")

    st.subheader("🔍 Filters")

    all_stores = sorted(df["store_id"].unique())
    sel_stores = st.multiselect("Store(s)", all_stores, default=all_stores)

    all_cats = sorted(df["category"].unique())
    sel_cats = st.multiselect("Category", all_cats, default=all_cats)

    date_min = df["date"].min().date()
    date_max = df["date"].max().date()
    sel_dates = st.date_input(
        "Date Range",
        value=(date_min, date_max),
        min_value=date_min,
        max_value=date_max
    )

    st.markdown("---")
    st.markdown("**Model Info**")
    st.info("🤖 Random Forest Regressor\n\nR² = 0.795 | RMSE ≈ 21 units")
    st.markdown("---")
    st.caption("© 2024 Portfolio Project")

# ── Apply filters ─────────────────────────────────────────────────────────────
if len(sel_dates) == 2:
    start_d, end_d = pd.Timestamp(sel_dates[0]), pd.Timestamp(sel_dates[1])
else:
    start_d, end_d = df["date"].min(), df["date"].max()

mask = (
    df["store_id"].isin(sel_stores) &
    df["category"].isin(sel_cats) &
    df["date"].between(start_d, end_d)
)
fdf = df[mask].copy()   # filtered DataFrame


# ══════════════════════════════════════════════════════════════════════════════
# MAIN CONTENT  — Tabbed layout
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "📈 Sales Trends",
    "🤖 Forecast",
    "📦 Inventory",
    "📋 Data Explorer",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-header">📊 Executive Overview</div>', unsafe_allow_html=True)

    # ── KPI Cards ─────────────────────────────────────────────────────────────
    total_rev   = fdf["revenue"].sum()
    total_units = fdf["sales_quantity"].sum()
    avg_daily   = fdf.groupby("date")["sales_quantity"].sum().mean()
    stockout_pct = (fdf["inventory_level"] == 0).mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="kpi-card">
            <div class="kpi-title">💰 Total Revenue</div>
            <div class="kpi-value">₹{total_rev/1e6:.1f}M</div>
            <div class="kpi-delta">▲ Filtered period</div>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="kpi-card" style="border-left-color:#43A047;">
            <div class="kpi-title">📦 Units Sold</div>
            <div class="kpi-value">{total_units:,.0f}</div>
            <div class="kpi-delta">All stores & categories</div>
        </div>""", unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="kpi-card" style="border-left-color:#F57C00;">
            <div class="kpi-title">📅 Avg Daily Sales</div>
            <div class="kpi-value">{avg_daily:,.0f}</div>
            <div class="kpi-delta">Units per day</div>
        </div>""", unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="kpi-card" style="border-left-color:#E53935;">
            <div class="kpi-title">⚠️ Stock-out Rate</div>
            <div class="kpi-value">{stockout_pct:.1f}%</div>
            <div class="kpi-delta">Days with zero inventory</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Revenue by Category (pie) + by Store (bar) ────────────────────────────
    left, right = st.columns(2)

    with left:
        st.subheader("Revenue Split by Category")
        cat_rev = fdf.groupby("category")["revenue"].sum()
        fig, ax = plt.subplots(figsize=(5, 4))
        colors  = ["#0288D1","#43A047","#F57C00","#8E24AA","#E53935"]
        wedges, texts, autotexts = ax.pie(
            cat_rev.values, labels=cat_rev.index,
            autopct="%1.1f%%", colors=colors,
            startangle=140, pctdistance=0.82,
            wedgeprops=dict(width=0.6, edgecolor="white")   # donut
        )
        for t in autotexts:
            t.set_fontsize(9)
        ax.set_title("Revenue by Category", fontsize=12, fontweight="bold")
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with right:
        st.subheader("Revenue by Store")
        store_rev = fdf.groupby("store_id")["revenue"].sum().sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.set_facecolor("#F8F9FA")
        fig.patch.set_facecolor("#F8F9FA")
        bars = ax.bar(store_rev.index, store_rev.values / 1e6,
                      color=["#0288D1","#26A69A","#66BB6A","#FFA726","#EF5350"],
                      edgecolor="white")
        for bar, val in zip(bars, store_rev.values / 1e6):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                    f"₹{val:.1f}M", ha="center", fontsize=9, fontweight="bold")
        ax.set_ylabel("Revenue (₹ Millions)")
        ax.set_title("Store-wise Revenue", fontsize=12, fontweight="bold")
        ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.7)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Inventory alert summary ───────────────────────────────────────────────
    if not inv_df.empty:
        st.markdown("---")
        st.subheader("📦 Inventory Health Summary")
        crit  = (inv_df["alert_level"] == "CRITICAL").sum()
        warn  = (inv_df["alert_level"] == "WARNING").sum()
        ok    = (inv_df["alert_level"] == "OK").sum()
        a1, a2, a3 = st.columns(3)
        with a1:
            st.metric("🔴 Critical — Order NOW", crit, delta=None)
        with a2:
            st.metric("🟡 Warning — Order Soon", warn, delta=None)
        with a3:
            st.metric("🟢 Healthy Stock", ok, delta=None)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — SALES TRENDS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-header">📈 Sales Trends</div>', unsafe_allow_html=True)

    # ── Daily trend with rolling average ──────────────────────────────────────
    daily = fdf.groupby("date")["sales_quantity"].sum().reset_index()
    daily["rolling_7d"]  = daily["sales_quantity"].rolling(7,  min_periods=1).mean()
    daily["rolling_30d"] = daily["sales_quantity"].rolling(30, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(13, 4.5))
    ax.set_facecolor("#F8F9FA"); fig.patch.set_facecolor("#F8F9FA")
    ax.fill_between(daily["date"], daily["sales_quantity"],
                    color="#B3E5FC", alpha=0.4, label="Daily Sales")
    ax.plot(daily["date"], daily["rolling_7d"],
            color="#0288D1", linewidth=2, label="7-day MA")
    ax.plot(daily["date"], daily["rolling_30d"],
            color="#E64A19", linewidth=1.5, linestyle="--", label="30-day MA")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, fontsize=9)
    ax.set_title("Daily Sales Volume with Moving Averages",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units Sold")
    ax.legend(fontsize=9)
    ax.grid(linestyle="--", linewidth=0.4, alpha=0.7)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # ── Monthly revenue + weekday pattern ─────────────────────────────────────
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Monthly Revenue Trend")
        monthly = fdf.copy()
        monthly["month_str"] = monthly["date"].dt.to_period("M").astype(str)
        mon_rev = monthly.groupby("month_str")["revenue"].sum()

        # keep last 24 months
        mon_rev = mon_rev.tail(24)
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.set_facecolor("#F8F9FA"); fig.patch.set_facecolor("#F8F9FA")
        ax.bar(range(len(mon_rev)), mon_rev.values / 1e3,
               color="#0288D1", edgecolor="white", alpha=0.85)
        ax.set_xticks(range(0, len(mon_rev), 3))
        ax.set_xticklabels(mon_rev.index[::3], rotation=40, fontsize=8)
        ax.set_ylabel("Revenue (₹ Thousands)")
        ax.set_title("Monthly Revenue", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col2:
        st.subheader("Sales by Day of Week")
        day_order = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
        fdf_copy  = fdf.copy()
        fdf_copy["dow"] = fdf_copy["date"].dt.dayofweek
        dow_avg   = fdf_copy.groupby("dow")["sales_quantity"].mean()

        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.set_facecolor("#F8F9FA"); fig.patch.set_facecolor("#F8F9FA")
        colors = ["#EF5350" if i >= 5 else "#42A5F5" for i in range(7)]
        ax.bar(day_order, dow_avg.values, color=colors, edgecolor="white")
        ax.set_ylabel("Avg Units Sold")
        ax.set_title("Day-of-Week Pattern", fontsize=11, fontweight="bold")
        ax.grid(axis="y", linestyle="--", linewidth=0.4, alpha=0.7)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── Category breakdown ────────────────────────────────────────────────────
    st.subheader("Category-wise Sales Over Time")
    sel_cat_trend = st.selectbox("Select category", ["All"] + sorted(fdf["category"].unique()))
    cat_df = fdf if sel_cat_trend == "All" else fdf[fdf["category"] == sel_cat_trend]
    cat_daily = cat_df.groupby(["date","category"])["sales_quantity"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.set_facecolor("#F8F9FA"); fig.patch.set_facecolor("#F8F9FA")
    palette = {"Electronics":"#0288D1","Clothing":"#43A047",
               "Groceries":"#F57C00","Home & Kitchen":"#8E24AA","Sports":"#E53935"}
    for cat, grp in cat_daily.groupby("category"):
        rolling = grp["sales_quantity"].rolling(7, min_periods=1).mean()
        ax.plot(grp["date"], rolling, linewidth=2,
                color=palette.get(cat, "gray"), label=cat)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.xticks(rotation=30, fontsize=9)
    ax.set_title("7-day Rolling Sales by Category", fontsize=12, fontweight="bold")
    ax.set_xlabel("Date"); ax.set_ylabel("Units (7d Rolling)")
    ax.legend(fontsize=9, ncol=2)
    ax.grid(linestyle="--", linewidth=0.4, alpha=0.7)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — FORECAST
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-header">🤖 Sales Forecast</div>', unsafe_allow_html=True)

    # ── Model metrics ─────────────────────────────────────────────────────────
    m1, m2, m3 = st.columns(3)
    m1.metric("Model", "Random Forest")
    m2.metric("R² Score", "0.795")
    m3.metric("MAE", "~10 units")

    st.markdown("---")

    # ── Actual vs Predicted (test set) ────────────────────────────────────────
    if not test_pred.empty:
        st.subheader("📉 Actual vs Predicted Sales (Test Set — Jul–Dec 2023)")
        daily_test = (
            test_pred.groupby("date")[["sales_quantity","predicted_sales"]]
            .sum().reset_index()
        )
        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.set_facecolor("#F8F9FA"); fig.patch.set_facecolor("#F8F9FA")
        ax.plot(daily_test["date"], daily_test["sales_quantity"],
                color="#455A64", linewidth=1.8, label="Actual")
        ax.plot(daily_test["date"], daily_test["predicted_sales"],
                color="#E64A19", linewidth=1.8, linestyle="--", label="Predicted")
        ax.fill_between(daily_test["date"],
                        daily_test["sales_quantity"],
                        daily_test["predicted_sales"],
                        alpha=0.15, color="#E64A19")
        ax.set_title("Test Set: Actual vs Predicted Daily Sales",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Date"); ax.set_ylabel("Total Units")
        ax.legend()
        ax.grid(linestyle="--", linewidth=0.4, alpha=0.7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # ── 30-day future forecast ────────────────────────────────────────────────
    if not future_df.empty:
        st.markdown("---")
        st.subheader("📅 30-Day Future Forecast")

        # Filter by selected stores
        fut_filtered = future_df[future_df["store_id"].isin(sel_stores)]
        fut_daily    = fut_filtered.groupby("date")["predicted_sales"].sum().reset_index()

        # Last 60 days of historical data for context
        hist_last = (
            fdf[fdf["store_id"].isin(sel_stores)]
            .groupby("date")["sales_quantity"].sum()
            .reset_index()
            .tail(60)
        )

        fig, ax = plt.subplots(figsize=(13, 4.5))
        ax.set_facecolor("#F8F9FA"); fig.patch.set_facecolor("#F8F9FA")
        ax.plot(hist_last["date"], hist_last["sales_quantity"],
                color="#0288D1", linewidth=2, label="Historical (last 60 days)")
        ax.plot(fut_daily["date"], fut_daily["predicted_sales"],
                color="#E64A19", linewidth=2, linestyle="--",
                marker="o", markersize=5, label="30-day Forecast")
        ax.axvline(x=fdf["date"].max(), color="gray",
                   linestyle=":", linewidth=1.2, label="Forecast start")
        ax.fill_between(fut_daily["date"],
                        fut_daily["predicted_sales"] * 0.9,
                        fut_daily["predicted_sales"] * 1.1,
                        alpha=0.15, color="#E64A19", label="±10% band")
        ax.set_title("30-Day Sales Forecast with Confidence Band",
                     fontsize=12, fontweight="bold")
        ax.set_xlabel("Date"); ax.set_ylabel("Predicted Units")
        ax.legend(fontsize=9)
        ax.grid(linestyle="--", linewidth=0.4, alpha=0.7)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
        plt.xticks(rotation=30, fontsize=9)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        # Summary table
        st.subheader("Forecast Summary by Store")
        fut_store = (
            future_df.groupby("store_id")["predicted_sales"]
            .agg(["sum","mean","min","max"])
            .reset_index()
            .rename(columns={"sum":"Total (30d)","mean":"Daily Avg",
                              "min":"Min Day","max":"Max Day"})
        )
        for col in ["Total (30d)","Daily Avg","Min Day","Max Day"]:
            fut_store[col] = fut_store[col].round(0).astype(int)
        st.dataframe(fut_store, use_container_width=True, hide_index=True)

    # ── Feature importance image ───────────────────────────────────────────────
    fi_path = os.path.join(PLOTS_DIR, "07_feature_importance.png")
    if os.path.exists(fi_path):
        st.markdown("---")
        st.subheader("🔑 Feature Importance")
        st.image(fi_path, caption="Top features driving the forecast model", use_column_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — INVENTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-header">📦 Inventory Optimization</div>', unsafe_allow_html=True)

    if inv_df.empty:
        st.warning("Inventory report not found. Run `python main.py` first.")
    else:
        # ── Alert filter ──────────────────────────────────────────────────────
        alert_filter = st.radio(
            "Filter by Alert Level",
            ["All", "🔴 CRITICAL", "🟡 WARNING", "🟢 OK"],
            horizontal=True
        )
        level_map = {"All": None, "🔴 CRITICAL": "CRITICAL",
                     "🟡 WARNING": "WARNING", "🟢 OK": "OK"}
        selected_level = level_map[alert_filter]

        inv_show = inv_df.copy()
        if selected_level:
            inv_show = inv_show[inv_show["alert_level"] == selected_level]
        if sel_stores:
            inv_show = inv_show[inv_show["store_id"].isin(sel_stores)]
        if sel_cats:
            inv_show = inv_show[inv_show["category"].isin(sel_cats)]

        st.caption(f"Showing {len(inv_show)} of {len(inv_df)} SKUs")

        # ── Colour-coded table ────────────────────────────────────────────────
        def colour_alert(val):
            colours = {"CRITICAL":"background-color:#FFEBEE;color:#C62828;font-weight:700",
                       "WARNING": "background-color:#FFF8E1;color:#F57F17;font-weight:700",
                       "OK":      "background-color:#E8F5E9;color:#2E7D32;font-weight:700"}
            return colours.get(val, "")

        display_cols = ["store_id","product_id","category",
                        "avg_daily_demand","safety_stock","reorder_point",
                        "avg_inventory","eoq","alert_level","recommended_order"]
        styled = (
            inv_show[display_cols]
            .style
            .applymap(colour_alert, subset=["alert_level"])
            .format({"avg_daily_demand":"{:.1f}","safety_stock":"{:.1f}",
                     "reorder_point":"{:.1f}","avg_inventory":"{:.1f}",
                     "eoq":"{:.0f}","recommended_order":"{:.0f}"})
        )
        st.dataframe(styled, use_container_width=True, height=420, hide_index=True)

        st.markdown("---")

        # ── Formula explainer ─────────────────────────────────────────────────
        with st.expander("📐 Inventory Formulas & Logic"):
            st.markdown("""
**Safety Stock (SS)**
> Protects against demand variability and supply delays.

```
SS = z × σ_demand × √(Lead Time)
```
*z = 1.65 (95% service level), σ = std dev of daily sales*

---

**Reorder Point (ROP)**
> Trigger a purchase order when inventory falls to this level.

```
ROP = (Average Daily Demand × Lead Time) + Safety Stock
```

---

**Economic Order Quantity (EOQ)**
> Optimal batch size balancing ordering & holding costs.

```
EOQ = √( 2 × Annual Demand × Ordering Cost / Holding Cost per Unit )
```

---

**Alert Levels**
| Badge | Condition | Action |
|-------|-----------|--------|
| 🔴 CRITICAL | Inventory ≤ Safety Stock | Order **immediately** |
| 🟡 WARNING  | Inventory ≤ Reorder Point | Order **soon** |
| 🟢 OK       | Inventory > Reorder Point | Monitor |
            """)

        # ── Plots ─────────────────────────────────────────────────────────────
        st.markdown("---")
        p1, p2 = st.columns(2)
        with p1:
            path = os.path.join(PLOTS_DIR, "10_reorder_alerts.png")
            if os.path.exists(path):
                st.image(path, caption="Alert Levels by Store", use_column_width=True)
        with p2:
            path = os.path.join(PLOTS_DIR, "12_safety_stock_vs_inventory.png")
            if os.path.exists(path):
                st.image(path, caption="Inventory vs Safety Stock", use_column_width=True)

        st.markdown("---")
        path = os.path.join(PLOTS_DIR, "11_eoq_by_category.png")
        if os.path.exists(path):
            st.image(path, caption="EOQ Distribution by Category", use_column_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<div class="section-header">📋 Data Explorer</div>', unsafe_allow_html=True)

    subtab1, subtab2, subtab3 = st.tabs(["Raw Data", "EDA Plots", "Forecast Data"])

    with subtab1:
        st.caption(f"Filtered dataset: {len(fdf):,} rows")
        n_rows = st.slider("Rows to display", 50, 500, 100, step=50)
        st.dataframe(
            fdf.head(n_rows).style.format({
                "sales_quantity": "{:.0f}",
                "price": "₹{:.2f}",
                "revenue": "₹{:.2f}",
                "inventory_level": "{:.0f}",
            }),
            use_container_width=True, height=420
        )
        # Quick stats
        st.subheader("Descriptive Statistics")
        st.dataframe(
            fdf[["sales_quantity","price","revenue","inventory_level"]]
            .describe().round(2),
            use_container_width=True
        )

    with subtab2:
        plot_files = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith(".png")])
        if plot_files:
            chosen = st.selectbox("Select a plot", plot_files)
            st.image(os.path.join(PLOTS_DIR, chosen), use_column_width=True)
        else:
            st.info("No plots found. Run `python main.py` first.")

    with subtab3:
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Test Predictions (sample)")
            if not test_pred.empty:
                st.dataframe(test_pred[["date","store_id","product_id",
                                        "sales_quantity","predicted_sales"]].head(200),
                             use_container_width=True, hide_index=True)
            else:
                st.info("Run the pipeline first.")
        with col_b:
            st.subheader("30-Day Future Forecast")
            if not future_df.empty:
                st.dataframe(future_df.head(200),
                             use_container_width=True, hide_index=True)
            else:
                st.info("Run the pipeline first.")
