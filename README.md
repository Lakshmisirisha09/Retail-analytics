# 🛒 Retail Sales Forecasting & Inventory Optimization System

> **A portfolio-ready, end-to-end retail analytics pipeline built with Python, Pandas, Scikit-learn, and Streamlit.**

---

## 📌 Table of Contents
1. [Project Overview](#-project-overview)
2. [Problem Statement](#-problem-statement)
3. [Industry Relevance](#-industry-relevance)
4. [Tech Stack](#-tech-stack)
5. [Project Architecture](#-project-architecture)
6. [Folder Structure](#-folder-structure)
7. [Dataset](#-dataset)
8. [How to Run](#-how-to-run)
9. [Module Descriptions](#-module-descriptions)
10. [Output Explanation](#-output-explanation)
11. [Inventory Formulas](#-inventory-formulas)
12. [Model Performance](#-model-performance)
13. [Sample Screenshots](#-sample-screenshots)
14. [Future Improvements](#-future-improvements)

---

## 🔍 Project Overview

This project simulates a **real-world retail analytics system** used by companies like Amazon, Walmart, and Flipkart to:

- **Forecast future sales** using machine learning (Random Forest Regressor)
- **Optimize inventory decisions** using proven supply chain formulas (ROP, Safety Stock, EOQ)
- **Visualise insights** through an interactive Streamlit dashboard
- **Alert store managers** when stock levels are dangerously low

The entire pipeline runs on a **synthetic dataset** (no API keys or paid data required).

---

## 🧩 Problem Statement

Retail businesses lose billions annually due to two opposing inventory problems:

| Problem | Cause | Business Impact |
|---------|-------|-----------------|
| **Overstock** | Ordering too much | Increased holding costs, wastage |
| **Stockout** | Running out of items | Lost sales, unhappy customers |

**This system solves both** by:
1. Accurately predicting future demand (forecasting)
2. Calculating the exact moment to reorder (Reorder Point)
3. Recommending the optimal order quantity (EOQ)

---

## 🏭 Industry Relevance

This type of system is used across:

- 🛒 **E-commerce** (Amazon, Flipkart) — dynamic inventory across thousands of SKUs
- 🏪 **Supermarkets** (BigBazaar, DMart) — perishable goods management
- 👗 **Fashion Retail** (Zara, H&M) — seasonal demand forecasting
- 💊 **Pharma Supply Chain** — critical safety stock calculations
- 🏭 **Manufacturing** — raw material procurement planning

---

## 🛠 Tech Stack

| Component | Technology |
|-----------|-----------|
| Language | Python 3.10+ |
| Data Manipulation | Pandas, NumPy |
| Machine Learning | Scikit-learn (Random Forest) |
| Statistical Analysis | SciPy |
| Visualisation | Matplotlib, Seaborn |
| Dashboard | Streamlit |
| Model Persistence | Pickle (joblib) |

---

## 🏗 Project Architecture

```
Raw CSV Data
     │
     ▼
┌─────────────────────┐
│  Data Preprocessing │  ← Clean, validate, sort
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│        EDA          │  ← 6 diagnostic plots
└─────────┬───────────┘
          │
          ▼
┌─────────────────────┐
│ Feature Engineering │  ← Lag, rolling, calendar features
└─────────┬───────────┘
          │
     ┌────┴────┐
     ▼         ▼
┌─────────┐ ┌───────────────────┐
│Forecast │ │Inventory Optimiz. │
│   ML    │ │  ROP / SS / EOQ   │
└────┬────┘ └────────┬──────────┘
     │               │
     ▼               ▼
┌─────────────────────────────────┐
│     Streamlit Dashboard         │
│  KPIs | Trends | Alerts | Data  │
└─────────────────────────────────┘
```

---

## 📁 Folder Structure

```
Retail-Sales-Forecasting-Inventory-Optimization/
│
├── data/
│   ├── generate_data.py          ← Synthetic dataset generator
│   └── retail_sales_data.csv     ← Generated dataset (82K rows)
│
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py     ← Load, clean, validate
│   ├── eda.py                    ← 6 EDA plots
│   ├── feature_engineering.py    ← Lag/rolling/calendar features
│   ├── forecasting.py            ← RF model, evaluation, forecast
│   └── inventory_optimization.py ← ROP, Safety Stock, EOQ, alerts
│
├── app/
│   └── app.py                    ← Streamlit dashboard (5 tabs)
│
├── models/
│   └── forecasting_model.pkl     ← Trained Random Forest model
│
├── outputs/
│   ├── plots/                    ← 12 PNG visualisations
│   ├── predictions/
│   │   ├── test_predictions.csv  ← Model test set results
│   │   └── future_forecast_30d.csv ← 30-day ahead forecast
│   └── reports/
│       └── inventory_report.csv  ← Full inventory alert report
│
├── notebooks/
│   └── analysis.ipynb            ← Jupyter exploration notebook
│
├── main.py                       ← 🚀 Run the full pipeline
├── requirements.txt
└── README.md
```

---

## 📊 Dataset

The synthetic dataset contains **82,125 rows** spanning **3 years** (2021–2023) across:

| Dimension | Values |
|-----------|--------|
| Stores | S001 – S005 (5 stores) |
| Products | P001 – P015 (15 SKUs) |
| Categories | Electronics, Clothing, Groceries, Home & Kitchen, Sports |
| Date Range | 2021-01-01 → 2023-12-31 |

**Columns:**

| Column | Description |
|--------|-------------|
| `date` | Transaction date |
| `store_id` | Store identifier |
| `product_id` | Product SKU |
| `category` | Product category |
| `sales_quantity` | Units sold |
| `price` | Unit price (₹) |
| `inventory_level` | Stock on hand |
| `revenue` | `sales_quantity × price` |

**Realism features baked in:**
- ✅ Weekly seasonality (weekends +25–35%)
- ✅ Monthly seasonality (Q4 festival surge +30–40%)
- ✅ Random demand spikes (flash sales, viral trends)
- ✅ Stock-out events (~5% of days)
- ✅ Price variation (±8% per day)

---

## 🚀 How to Run

### 1. Clone / download the project
```bash
git clone https://github.com/yourusername/retail-forecasting.git
cd retail-forecasting
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate       # Linux / Mac
venv\Scripts\activate          # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Generate the dataset
```bash
python data/generate_data.py
```

### 5. Run the full ML pipeline
```bash
python main.py
```
This will:
- Preprocess & clean data
- Generate 6 EDA plots
- Engineer 21 ML features
- Train Random Forest (~30 seconds)
- Evaluate model (R² ≈ 0.80)
- Generate 30-day sales forecast
- Compute inventory alerts
- Save all outputs to `outputs/`

### 6. Launch the Streamlit dashboard
```bash
streamlit run app/app.py
```
Open your browser at **http://localhost:8501**

---

## 📦 Module Descriptions

### `data/generate_data.py`
Creates the synthetic retail dataset with realistic demand patterns, seasonality, and stockout events.

### `src/data_preprocessing.py`
- Loads the CSV
- Parses dates
- Fills missing values (median for numeric, mode for categorical)
- Removes outliers (Z-score > 4.0)
- Sorts chronologically per store-product

### `src/eda.py`
Generates 6 publication-quality plots:
1. Daily sales trend (with 7-day rolling avg)
2. Category revenue heatmap (monthly)
3. Store revenue comparison
4. Day-of-week sales pattern
5. Feature correlation heatmap
6. Stock-out frequency by category

### `src/feature_engineering.py`
Builds 21 ML-ready features:
- **Calendar**: day, month, quarter, weekday, week_of_year, is_weekend, is_festival_season
- **Lag features**: lag_1d, lag_7d, lag_14d, lag_30d (previous sales)
- **Rolling stats**: 7d and 30d rolling mean & std deviation
- **Price**: raw price + deviation from category average
- **Encoded**: store, product, category label-encoded

### `src/forecasting.py`
- Time-based train/test split (no data leakage)
- Trains `RandomForestRegressor(n_estimators=150, max_depth=12)`
- Evaluates with RMSE, MAE, R²
- Generates 30-day future forecast per store-product
- Saves model to `models/forecasting_model.pkl`

### `src/inventory_optimization.py`
Implements 3 inventory science formulas:
- **Safety Stock**: `z × σ × √L`
- **Reorder Point**: `(D_avg × L) + SS`
- **Economic Order Quantity**: `√(2 × D × S / H)`
- Assigns CRITICAL / WARNING / OK alerts to every SKU

---

## 📈 Output Explanation

### Plots (`outputs/plots/`)

| File | Description |
|------|-------------|
| `01_sales_trend.png` | Historical sales with 7-day rolling average |
| `02_category_revenue_heatmap.png` | Monthly revenue by category (heatmap) |
| `03_store_revenue_comparison.png` | Total revenue per store |
| `04_weekday_sales_pattern.png` | Average sales by day of week |
| `05_correlation_heatmap.png` | Feature correlation matrix |
| `06_stockout_frequency.png` | Stock-out events by category |
| `07_feature_importance.png` | Top-15 ML feature importances |
| `08_actual_vs_predicted.png` | Test set forecast accuracy |
| `09_future_forecast.png` | 30-day ahead forecast |
| `10_reorder_alerts.png` | Inventory alerts by store |
| `11_eoq_by_category.png` | EOQ distribution by category |
| `12_safety_stock_vs_inventory.png` | Safety stock adequacy scatter |

### Reports (`outputs/reports/`)
- **`inventory_report.csv`**: Full SKU-level inventory analysis with alert levels and recommended order quantities

### Predictions (`outputs/predictions/`)
- **`test_predictions.csv`**: Actual vs predicted sales for the test period
- **`future_forecast_30d.csv`**: 30-day ahead predictions per store-product

---

## 📐 Inventory Formulas

```
Safety Stock  = z × σ_demand × √(Lead Time)
              = 1.65 × std(daily sales) × √(lead days)

Reorder Point = (Average Daily Demand × Lead Time) + Safety Stock

Economic Order Qty = √( (2 × Annual Demand × Ordering Cost) / Holding Cost )

where:
  z            = 1.65  (95% service level, from standard normal table)
  Lead Time    = category-specific (2–7 days)
  Ordering Cost = ₹500 per order (fixed)
  Holding Cost  = 20% of unit price per year
```

---

## 📉 Model Performance

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **R²** | 0.795 | Model explains 79.5% of sales variance |
| **RMSE** | ~21 units | Average error of 21 units per store-product-day |
| **MAE** | ~10 units | Median error of just 10 units |

Most important predictors (from feature importance):
1. `rolling_mean_7d` — recent sales trend
2. `lag_1d` — yesterday's sales
3. `lag_7d` — same day last week
4. `is_festival_season` — Oct–Dec demand spike
5. `rolling_mean_30d` — monthly baseline

---

## 🔮 Future Improvements

- [ ] Add **LSTM / Prophet** model for time-series forecasting
- [ ] Integrate **real Kaggle retail dataset** (Rossmann / M5 competition data)
- [ ] Add **price elasticity** modelling
- [ ] Implement **ABC-XYZ analysis** for inventory classification
- [ ] Add **supplier lead time variability** into safety stock
- [ ] Deploy dashboard to **Streamlit Cloud** (free hosting)
- [ ] Add **email/SMS alerts** for CRITICAL inventory items
- [ ] Build **REST API** (FastAPI) to serve predictions

---

## 👨‍💻 Author

Built as a portfolio project demonstrating:
- End-to-end ML pipeline design
- Supply chain domain knowledge
- Clean, modular Python code
- Professional data visualisation
- Interactive dashboard development

---
