# Stockvane

**Retail Inventory & Reorder Optimisation System**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Stockvane is a lightweight inventory management tool for small retail businesses that do not have product-level stock tracking in their point-of-sale system. It converts periodic stock counts into sales data, forecasts demand with machine learning, applies a periodic-review replenishment policy, and generates supplier-ready purchase orders.

**Live demo:** [stockvane.streamlit.app](https://stockvane.streamlit.app)

![Dashboard](docs/dashboard.png)

---

## Table of Contents

- [Background](#background)
- [Key Features](#key-features)
- [Methodology](#methodology)
- [Simulation Results](#simulation-results)
- [Tech Stack](#tech-stack)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Data](#data)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Author](#author)

---

## Background

Many independent retailers record sales at the till without linking them to individual products. As a result, stock levels are checked manually and replenishment decisions rely on judgement rather than data. This typically leads to two problems:

- **Stockouts of high-demand products**, resulting in lost sales.
- **Excess inventory of low-demand products**, which ties up working capital and occupies shelf space needed for faster-moving lines.

Stockvane was developed to address these issues in a specialist vape retail environment with a large range of low-cost SKUs, many flavour and strength variants, and weekly replenishment.

## Key Features

| Area | Capability |
|---|---|
| **Stock control** | Weekly stock count by typing or with a USB barcode scanner; sales derived from opening stock, deliveries and closing count |
| **EPOS integration** | Import sales reports and product lists from any EPOS or spreadsheet (CSV/Excel); lines matched by barcode, code or name |
| **Product management** | Add, edit and remove products and categories in the app; in-store EAN-13 barcodes generated automatically |
| **Shrinkage check** | Compares expected stock (from EPOS sales) with the shelf count to flag missing units and their value |
| **Replenishment** | Order-up-to target levels per SKU and automatically generated purchase orders grouped by supplier |
| **Target optimisation** | AI target per SKU set at the 90th percentile of next week's forecast |
| **AI demand forecasting** | Machine learning forecast for each SKU over the next 4 weeks, with a likely range, back-tested accuracy and at-risk alerts |
| **AI autopilot** | Optional weekly automation: targets updated from the forecast and orders placed automatically |
| **Sales history** | Up to 12 months of revenue and units, grouped weekly, fortnightly, monthly, half-yearly or yearly |
| **Demand analysis** | Sales over 1, 2 and 4 weeks, charts by week, fortnight or month, average weekly demand, trend direction and velocity classification |
| **Dashboard drill-down** | Clickable KPI cards that open searchable lists of all products, out-of-stock and low-stock items, weekly sales and stock value |
| **Exception reporting** | Out-of-stock, low-stock and overstock alerts, plus a dead stock report showing capital tied up |
| **Purchase orders** | Approved orders become numbered POs, one per supplier, tracked from open to received |
| **Goods in** | Receive deliveries against the PO by uploading the supplier's delivery note (Excel/CSV), typing quantities, scanning items or reading a photo of the paper note with AI; short, missing and unordered lines are flagged and a supplier claim message is drafted |
| **Stock ledger** | Every movement in and out (deliveries, sales, adjustments, damages, counts, shrinkage) recorded with week and reference |
| **Supplier performance** | Fill rate, lines delivered in full, on-time rate and lead time per supplier, built from received POs |
| **Ordering workflow** | Order approval step, optional automatic approval, CSV export and pre-formatted supplier messages |
| **Policy comparison** | Side-by-side simulation of a fixed-target policy against the optimised policy under identical demand |

### How stock is tracked

Stockvane keeps a running (perpetual) stock balance: **stock on hand = opening stock + goods in − sales ± adjustments**.

| Movement | Where it comes from |
|---|---|
| **Stock in** | Goods in: the supplier's delivery note is checked against the purchase order and confirmed. Paper notes can be photographed and read by AI, or the supplier's Excel/CSV uploaded |
| **Stock out** | Weekly EPOS sales report import (CSV/Excel). If the till does not record products, the weekly shelf count gives sold = opening + deliveries − count |
| **Adjustments** | Damaged, expired, returned to supplier and customer returns, logged in the stock ledger |
| **Check** | Periodic shelf counts compared with the system balance to measure shrinkage |
| **Future** | Live EPOS API connection, so sales flow in automatically |

![Goods in](docs/goods_in.png)

![EPOS import](docs/epos_import.png)

![Supplier performance](docs/suppliers.png)

## Methodology

Stockvane applies a **periodic review, order-up-to (R, S)** inventory policy with weekly review.

**1. Sales derivation**

$$\text{Sales}_t = (\text{Closing stock}_{t-1} + \text{Deliveries}_t) - \text{Closing stock}_t$$

**2. Order quantity**

$$Q_t = \max(0,\; S - \text{Closing stock}_t)$$

where $S$ is the order-up-to (target) level for the SKU.

**3. Target level recommendation**

$$S = \lceil \bar{d} + z \cdot \sigma_d \rceil$$

where $\bar{d}$ is mean weekly sales over the last four weeks, $\sigma_d$ is the standard deviation of weekly sales, and $z = 1.28$ corresponds to an approximate 90% cycle service level.

**4. Stockout adjustment.** Observed sales understate true demand when a product is out of stock (censored demand). For each week in the review window that ended with zero stock, the estimate is uplifted by 25%, and one unit of buffer is added.

**5. Slow-moving stock.** SKUs with no sales across the review window are assigned a target of one unit to retain range presence while minimising holding cost.

**6. Overstock detection**

$$\text{Weeks of cover} = \frac{\text{Stock on hand}}{\bar{d}}$$

SKUs with more than eight weeks of cover and stock above target are flagged as overstock.

**7. AI demand forecasting**

- **Signal:** weekly demand per SKU = units sold + missed sales logged by staff when a customer asks for an out-of-stock item, which avoids the censored-demand problem.
- **Seasonal adjustment:** demand is adjusted for a retail calendar (pre-Christmas peak, January dip, summer lift) before modelling, then re-applied to forecasts.
- **Model:** a global gradient-boosted regressor (scikit-learn `HistGradientBoostingRegressor`, Poisson loss) trained across all SKUs on lagged demand, 4/8/12/26-week averages, volatility, category and price.
- **Uncertainty:** two quantile models (10th and 90th percentile) give a likely range. The AI target is the 90th percentile of next week's demand.
- **Horizon:** 4 weeks, forecast recursively.
- **Validation:** walk-forward back-test on the most recent 8 weeks. Mean absolute error was **1.20 units per SKU per week versus 1.29 for a 4-week moving average (about 7% lower)**.

![AI forecast](docs/ai_forecast.png)

## Simulation Results

Both policies were evaluated over 52 weeks of simulated demand across 139 SKUs, starting from identical inventory positions. The baseline policy holds a fixed target of three units for every SKU.

| Metric | Fixed target (baseline) | Stockvane | Change |
|---|---:|---:|---:|
| Fill rate | 70.5% | 93.4% | +22.9 pts |
| Lost sales (units) | 4,533 | 1,014 | −78% |
| SKU-weeks with lost sales | 1,584 | 530 | −67% |
| Gross profit | €62,845 | €81,533 | +30% |
| Inventory turnover (annualised) | 35.0 | 32.0 | −9% |
| Average inventory value (at cost) | €1,441 | €2,040 | +42% |

The optimised policy holds more inventory, concentrated in high-velocity SKUs. Turnover falls slightly because more safety stock is carried, but lost sales fall by more than three quarters and gross profit rises by 30%.

![Policy comparison](docs/comparison.png)

## Tech Stack

- **Python 3.10+**
- **Streamlit**: web interface
- **pandas / NumPy**: data processing and simulation
- **scikit-learn**: machine learning demand forecasting
- **openpyxl**: Excel file import
- **Plotly**: interactive charts
- **pytest**: unit and interface tests

## Getting Started

### Run locally

```bash
git clone https://github.com/abubakarkm/stockvane-inventory-system.git
cd stockvane-inventory-system
pip install -r requirements.txt
streamlit run app.py
```

### Run tests

```bash
pip install pytest
pytest
```

### Deploy

The app can be deployed free of charge on [Streamlit Community Cloud](https://share.streamlit.io) by connecting this repository and setting `app.py` as the entry point.

## Project Structure

```
├── app.py                 Streamlit application
├── stockvane/
│   ├── data.py            Product catalogue and demand simulation
│   ├── engine.py          Inventory logic and policy evaluation
│   ├── imports.py         EPOS/CSV import, column matching and barcodes
│   ├── vision.py          AI reading of delivery note photos
│   └── forecast.py        Machine learning demand forecasting
├── data/
│   └── products.csv       Product master data
├── docs/                  Screenshots
├── tests/                 Unit and interface tests
└── requirements.txt
```

## Data

The product range (139 SKUs across e-liquids, pod kits, BM6000 refill packs and replacement pods) reflects a specialist vape retailer in Ireland, and relative sales velocity per product is based on observed shop-floor demand. Retail prices are approximate. **Suppliers, unit costs, stock levels and sales figures are fictional**, and weekly demand is simulated using Poisson-distributed sales with product-level demand rates, trends and seasonal effects.

To use Stockvane with real data, replace `data/products.csv` with a product list containing the following columns:

`sku, category, brand, product, variant, supplier, unit_cost, price, target`

## Limitations

- The forecasting model is trained and tested on one year of simulated data; with real data, at least two years would be needed to learn seasonality without a predefined calendar.
- Results are based on simulated demand and a deliberately simple baseline. Real-world improvements are likely to be smaller where staff already adjust orders based on experience.
- Simulated supplier lead times are assumed to be shorter than the review period.
- Minimum order quantities, case sizes and supplier pricing tiers are not yet modelled.
- Data is held in session memory and is not persisted between visits.
- Reading delivery note photos needs an Anthropic API key (set as `ANTHROPIC_API_KEY` in Streamlit secrets); the other goods-in methods work without it. Extracted lines should be checked before confirming.

## Roadmap

- [ ] Persistent storage (SQLite or Google Sheets) so data is kept between visits
- [ ] Live EPOS connection via API (e.g. Square, Lightspeed, Shopify POS)
- [ ] Phone camera barcode scanning
- [ ] ABC analysis and cycle counting schedules
- [ ] Minimum order quantities, case sizes and supplier price tiers
- [ ] AI assistant to answer questions about stock and orders in plain English
- [ ] User authentication and role-based access

## Author

**Muhammad Abu Bakar**
MSc Procurement and Supply Chain, Griffith College Dublin
[LinkedIn](https://www.linkedin.com/in/muhammad-abu-bakar-85954713b) · [GitHub](https://github.com/abubakarkm)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
