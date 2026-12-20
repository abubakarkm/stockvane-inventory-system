"""Product catalogue and simulated weekly demand.

The product range reflects a specialist vape retailer in Ireland. Retail
prices are approximate. Suppliers, unit costs, stock levels and sales are
fictional and simulated, so no real business data is included.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .imports import ean13

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRODUCTS_CSV = DATA_DIR / "products.csv"

HISTORY_WEEKS = 52   # one year of history before "today"
FUTURE_WEEKS = 26    # weeks available to the "Simulate next week" button
START_DATE = date(2025, 12, 22)  # Monday of the first simulated week
DEFAULT_TARGET = 3   # the manual rule: keep about 3 of everything

# Speed tiers: average units sold per week (low, high)
TIERS = {
    "fast": (4.0, 7.0),
    "medium": (1.5, 3.5),
    "slow": (0.4, 1.2),
    "very_slow": (0.05, 0.25),
}

# Fictional suppliers
SUPPLIERS = {
    "Greenline Wholesale": "orders@greenline.example",
    "Northpoint Distribution": "sales@northpoint.example",
    "Harbour Vape Supplies": "trade@harbourvape.example",
    "Atlantic Device Distributors": "trade@atlanticdevices.example",
}

# Share of ordered units each (fictional) supplier usually delivers. Used to
# simulate short deliveries when orders are received automatically.
SUPPLIER_RELIABILITY = {
    "Greenline Wholesale": 0.97,
    "Northpoint Distribution": 0.90,
    "Harbour Vape Supplies": 0.85,
    "Atlantic Device Distributors": 0.94,
}

F, M, S, V = "fast", "medium", "slow", "very_slow"

# (category, brand, supplier, unit cost, retail price, [(product, variant, tier)])
_CATALOGUE_SPEC = [
    ("E-liquid", "Elfliq", "Greenline Wholesale", 2.10, 5.00, [
        ("Strawberry Kiwi", "20mg", F), ("Strawberry Kiwi", "10mg", F),
        ("Blueberry Sour Raspberry", "20mg", F), ("Blueberry Sour Raspberry", "10mg", M),
        ("Pineapple Ice", "20mg", F), ("Pineapple Ice", "10mg", M),
        ("Menthol", "20mg", F), ("Menthol", "10mg", M),
        ("Watermelon", "20mg", M), ("Cherry Cola", "20mg", M), ("Grape", "20mg", M),
        ("Kiwi Passion Fruit Guava", "20mg", M), ("Mango", "20mg", M),
        ("Blue Razz Lemonade", "20mg", M), ("Snoow Tobacco", "20mg", M),
        ("Elfturbo Ice", "20mg", S), ("Spearmint", "20mg", S), ("Sour Apple", "20mg", S),
        ("Cola", "20mg", S), ("Triple Melon", "20mg", S), ("Apple Peach", "20mg", S),
        ("Strawberry Raspberry Cherry Ice", "20mg", S),
        ("Pink Grapefruit", "20mg", V), ("Banana Ice", "20mg", V),
    ]),
    ("E-liquid", "Maryliq", "Northpoint Distribution", 2.60, 6.00, [
        ("Peach Strawberry Watermelon Ice", "20mg", F), ("Pineapple Mango", "20mg", F),
        ("Peach Ice", "20mg", F), ("Triple Berry Ice", "20mg", F),
        ("Blueberry Sour Raspberry", "20mg", F), ("Pineapple Ice", "20mg", F),
        ("Menthol", "20mg", F),
        ("Double Apple", "20mg", M), ("Watermelon Ice", "20mg", M),
        ("Blackcurrant Apple", "20mg", M), ("Strawberry Ice", "20mg", M),
        ("Triple Mango", "20mg", M),
        ("Cherry Ice", "20mg", S), ("Triple Melon", "20mg", S), ("Lemon Lime", "20mg", S),
        ("Blueberry Watermelon Lemonade", "20mg", S), ("Tropical Island", "20mg", S),
        ("Red Cherry", "20mg", S), ("Pink Lemonade", "20mg", S),
        ("Citrus Sunrise", "20mg", V), ("Lime Rum", "20mg", V), ("USA Mix", "20mg", V),
        ("Cherry Lemon Mint", "20mg", V),
    ]),
    ("E-liquid", "Elux Legend", "Harbour Vape Supplies", 2.00, 5.00, [
        ("Blueberry Sour Raspberry", "20mg", M), ("Pineapple Ice", "20mg", M),
        ("Menthol", "20mg", M),
        ("Mr Blue", "20mg", S), ("Tiger Blood", "20mg", S), ("Gummy Bear", "20mg", S),
        ("Pink Lemonade", "20mg", S), ("Straight Tobacco", "20mg", S),
        ("Red Berry Ice", "20mg", S), ("Blue Razz Cherry", "20mg", S),
        ("Fizzy Cherry", "20mg", S), ("Fresh Mint", "20mg", S), ("Cola", "20mg", S),
        ("Grape", "20mg", S), ("Strawberry Kiwi", "10mg", S),
        ("Blackcurrant Lemonade", "10mg", V), ("Summer Dream", "10mg", V),
    ]),
    ("E-liquid", "Bar Juice 5000", "Harbour Vape Supplies", 2.40, 6.00, [
        ("Pineapple Ice", "20mg", M),
        ("Watermelon", "20mg", S), ("Blueberry Watermelon", "20mg", S),
        ("White Peach Razz", "20mg", S), ("Cherry Ice", "20mg", S),
        ("Triple Mango", "20mg", S), ("Mr Blue", "20mg", S), ("Fresh Mint", "20mg", S),
        ("Peach Ice", "20mg", S), ("Lemon & Lime", "20mg", S),
        ("Pear Banana", "20mg", V), ("Orange Zest", "20mg", V),
    ]),
    ("Pod kit", "Lost Mary BM6000", "Northpoint Distribution", 7.50, 16.00, [
        ("Pineapple Ice", "Kit", F), ("Double Apple", "Kit", F),
        ("Blueberry Sour Raspberry", "Kit", F), ("Menthol", "Kit", F),
        ("Triple Mango", "Kit", M), ("Pink Lemonade", "Kit", M),
        ("Strawberry Ice", "Kit", M), ("Cherry Cola", "Kit", M),
        ("Watermelon Ice", "Kit", M), ("Blue Razz Lemonade", "Kit", M),
        ("Juicy Peach", "Kit", M), ("Strawberry Kiwi", "Kit", M),
        ("Triple Melon", "Kit", M), ("Banana Ice", "Kit", M), ("Lemon Lime", "Kit", M),
        ("Kiwi Passion Fruit Guava", "Kit", M), ("Fizzy Cherry", "Kit", M),
        ("Cola", "Kit", M), ("Blueberry", "Kit", M), ("Grape", "Kit", M),
        ("Strawberry Raspberry Cherry Ice", "Kit", M), ("Miami Mint", "Kit", S),
        ("Summer Grape", "Kit", S), ("Berry Apple Peach", "Kit", S),
        ("Blackberry Ice", "Kit", S), ("Raspberry Peach", "Kit", S),
        ("Triple Berry", "Kit", S), ("Fruit Punch", "Kit", V),
        ("Strawberry Watermelon", "Kit", V),
    ]),
    ("Prefilled pods", "Lost Mary BM6000 Refill", "Northpoint Distribution", 5.00, 12.00, [
        ("Pineapple Ice", "Pack", F), ("Double Apple", "Pack", F),
        ("Blueberry Sour Raspberry", "Pack", F), ("Menthol", "Pack", F),
        ("Triple Mango", "Pack", M), ("Pink Lemonade", "Pack", M),
        ("Strawberry Ice", "Pack", M), ("Watermelon Ice", "Pack", M),
        ("Strawberry Raspberry Cherry Ice", "Pack", M), ("Strawberry Kiwi", "Pack", M),
        ("Banana Ice", "Pack", M), ("Cherry Cola", "Pack", M), ("Grape", "Pack", M),
        ("Blueberry", "Pack", M),
        ("Strawberry Raspberry Blackberry", "Pack", S), ("Raspberry Peach", "Pack", S),
        ("Berry Apple Peach", "Pack", S), ("Triple Berry", "Pack", S),
        ("Cherry Ice", "Pack", S), ("Red Apple Ice", "Pack", S),
        ("Strawberry Watermelon", "Pack", V),
    ]),
    ("Pod kit", "Vaporesso", "Atlantic Device Distributors", 14.00, 30.00, [
        ("XROS 5 Mini", "Kit", M), ("XROS 4 Mini", "Kit", M), ("XROS 6 Mini", "Kit", M),
        ("XROS 5", "Kit", S), ("XROS 6", "Kit", S), ("XROS 4", "Kit", S),
        ("XROS Mini Retro", "Kit", S), ("XROS 3 Mini", "Kit", V), ("XROS 3", "Kit", V),
    ]),
    ("Pods & coils", "Vaporesso", "Atlantic Device Distributors", 4.50, 10.00, [
        ("XROS Pods 4pk", "0.6ohm", F), ("XROS Pods 4pk", "0.8ohm", M),
        ("XROS Pods 4pk", "1.0ohm", S), ("XROS Pods 4pk", "1.2ohm", V),
    ]),
]

# Approximate retail prices for Vaporesso kits, by model (overrides the default).
_KIT_PRICES = {
    "XROS 3": 25.00, "XROS 3 Mini": 20.00, "XROS 4": 30.00, "XROS 4 Mini": 25.00,
    "XROS 5": 35.00, "XROS 5 Mini": 28.00, "XROS 6": 40.00, "XROS 6 Mini": 32.00,
    "XROS Mini Retro": 30.00,
}


def build_catalogue(seed: int = 7) -> pd.DataFrame:
    """Return the sample product list with a hidden 'true' demand rate."""
    rng = np.random.default_rng(seed)
    rows = []
    n = 0
    for category, brand, supplier, cost, price, items in _CATALOGUE_SPEC:
        for name, variant, tier in items:
            n += 1
            lo, hi = TIERS[tier]
            item_price = _KIT_PRICES.get(name, price)
            item_cost = round(item_price * cost / price, 2)
            rows.append({
                "sku": f"SV{n:03d}",
                "barcode": ean13(n),
                "category": category,
                "brand": brand,
                "product": name,
                "variant": variant,
                "supplier": supplier,
                "unit_cost": item_cost,
                "price": item_price,
                "target": DEFAULT_TARGET,
                # simulation-only columns
                "base_rate": round(float(rng.uniform(lo, hi)), 2),
                "trend": round(float(rng.choice([0.995, 1.0, 1.0, 1.0, 1.005])), 3),
                "tier": tier,
            })
    return pd.DataFrame(rows)


def load_products() -> pd.DataFrame:
    """Load data/products.csv, creating it from the sample catalogue if missing."""
    if PRODUCTS_CSV.exists():
        df = pd.read_csv(PRODUCTS_CSV)
    else:
        df = build_catalogue()
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(PRODUCTS_CSV, index=False)
    # A real product list may not have the simulation columns.
    if "base_rate" not in df:
        df["base_rate"] = 1.0
    if "trend" not in df:
        df["trend"] = 1.0
    if "target" not in df:
        df["target"] = DEFAULT_TARGET
    if "barcode" not in df:
        df["barcode"] = [ean13(i + 1) for i in range(len(df))]
    df["barcode"] = df["barcode"].astype(str)
    return df


def week_start(week: int) -> date:
    """Monday of a simulated week."""
    return START_DATE + timedelta(weeks=int(week))


def week_label(week: int) -> str:
    return f"w/c {week_start(week):%d %b %Y}"


def season_factor(week: int) -> float:
    """Calendar demand multiplier: busy run-up to Christmas, quiet January,
    a small summer lift."""
    d = week_start(week)
    mid = d + timedelta(days=3)
    if mid.month == 12 and mid.day <= 24:
        return 1.35
    if (mid.month == 12 and mid.day > 24) or (mid.month == 1 and mid.day <= 14):
        return 0.8
    if mid.month in (6, 7, 8):
        return 1.08
    return 1.0


def simulate_demand(products: pd.DataFrame, weeks: int, seed: int = 42) -> np.ndarray:
    """Weekly customer demand per product, shape (weeks, n_products).

    Demand is what customers *want* to buy. Sales can be lower when the
    product is out of stock; staff log those requests as missed sales.
    """
    rng = np.random.default_rng(seed)
    base = products["base_rate"].to_numpy(dtype=float)
    trend = products["trend"].to_numpy(dtype=float)
    demand = np.zeros((weeks, len(products)), dtype=int)
    for w in range(weeks):
        rate = base * trend ** w * season_factor(w)
        demand[w] = rng.poisson(rate)
    return demand


def initial_stock(products: pd.DataFrame, seed: int = 3) -> np.ndarray:
    """Starting shelf stock. Slow sellers start overstocked, like a real shop
    where boxes of slow flavours pile up."""
    rng = np.random.default_rng(seed)
    stock = []
    for tier in products.get("tier", pd.Series(["medium"] * len(products))):
        if tier in ("slow", "very_slow"):
            stock.append(int(rng.integers(6, 15)))
        else:
            stock.append(int(rng.integers(2, 6)))
    return np.array(stock, dtype=int)
