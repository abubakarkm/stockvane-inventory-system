# Stockvane

**Retail Inventory & Reorder Optimisation System**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B?logo=streamlit&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

Stockvane is a lightweight inventory management tool for small retail businesses that do not have product-level stock tracking in their point-of-sale system. It converts periodic stock counts into sales data, applies a periodic-review replenishment policy, and generates supplier-ready purchase orders.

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
| **Stock control** | Weekly stock count entry, with sales derived automatically from opening stock, deliveries and closing count |
| **Replenishment** | Order-up-to target levels per SKU and automatically generated purchase orders grouped by supplier |
| **Target optimisation** | Data-driven target recommendations based on recent demand, variability and stockout history |
| **Demand analysis** | Sales over 1, 2 and 4 weeks, charts by week, fortnight or month, average weekly demand, trend direction and velocity classification |
| **Dashboard drill-down** | Clickable KPI cards that open searchable lists of all products, out-of-stock and low-stock items, weekly sales and stock value |
| **Exception reporting** | Out-of-stock, low-stock and overstock alerts, plus a dead stock report showing capital tied up |
| **Ordering workflow** | Order approval step, optional automatic approval, CSV export and pre-formatted supplier messages |
| **Policy comparison** | Side-by-side simulation of a fixed-target policy against the optimised policy under identical demand |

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

## Simulation Results

Both policies were evaluated over 38 weeks of simulated demand across 139 SKUs, starting from identical inventory positions. The baseline policy holds a fixed target of three units for every SKU.

| Metric | Fixed target (baseline) | Stockvane | Change |
|---|---:|---:|---:|
| Fill rate | 63.5% | 93.0% | +29.5 pts |
| Lost sales (units) | 4,610 | 884 | −81% |
| SKU-weeks with lost sales | 1,289 | 395 | −69% |
| Gross profit | €46,402 | €66,179 | +43% |
| Inventory turnover (annualised) | 33.5 | 34.0 | +1% |
| Average inventory value (at cost) | €1,520 | €2,133 | +40% |

The optimised policy holds more inventory overall, concentrated in high-velocity SKUs. Inventory turnover stays broadly unchanged, meaning the additional stock sells through at the same rate, while lost sales fall substantially and gross profit increases.

![Policy comparison](docs/comparison.png)

## Tech Stack

- **Python 3.10+**
- **Streamlit**: web interface
- **pandas / NumPy**: data processing and simulation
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
│   └── engine.py          Inventory logic and policy evaluation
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

- Results are based on simulated demand and a deliberately simple baseline. Real-world improvements are likely to be smaller where staff already adjust orders based on experience.
- Supplier lead times are assumed to be shorter than the review period.
- Minimum order quantities, case sizes and supplier pricing tiers are not yet modelled.
- Data is held in session memory and is not persisted between visits.

## Roadmap

- [ ] Persistent storage (SQLite or Google Sheets)
- [ ] Barcode scanning for stock counts
- [ ] Supplier lead times, minimum order quantities and case sizes
- [ ] Seasonal demand forecasting
- [ ] User authentication and role-based access

## Author

**Muhammad Abu Bakar**
MSc Procurement and Supply Chain, Griffith College Dublin
[LinkedIn](https://www.linkedin.com/in/muhammad-abu-bakar-85954713b) · [GitHub](https://github.com/abubakarkm)

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
