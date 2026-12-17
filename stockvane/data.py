"""Sample product catalogue and simulated weekly demand.

All brands, suppliers and quantities here are fictional placeholders used to
demonstrate the system. Replace data/products.csv with a real product list
to use the tool for an actual shop.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRODUCTS_CSV = DATA_DIR / "products.csv"

HISTORY_WEEKS = 12   # weeks of history generated before "today"
FUTURE_WEEKS = 26    # weeks available to the "Simulate next week" button
DEFAULT_TARGET = 3   # the manual rule: keep about 3 of everything

# Speed tiers: (label, low, high) average units sold per week
TIERS = {
    "fast": (4.0, 7.0),
    "medium": (1.5, 3.5),
    "slow": (0.4, 1.2),
    "very_slow": (0.05, 0.25),
}

SUPPLIERS = {
    "Greenline Wholesale": "orders@greenline.example",
    "Northpoint Distribution": "sales@northpoint.example",
    "Harbour Vape Supplies": "trade@harbourvape.example",
}

# (category, brand, supplier, unit cost, retail price, items, tier pattern)
_CATALOGUE_SPEC = [
    ("E-liquid", "Liffey Labs Salts", "Greenline Wholesale", 2.40, 5.99,
     [("Peach Ice", "20mg", "fast"), ("Peach Ice", "10mg", "medium"),
      ("Blueberry", "20mg", "slow"), ("Blue Razz", "20mg", "fast"),
      ("Watermelon Ice", "20mg", "fast"), ("Watermelon Ice", "10mg", "medium"),
      ("Strawberry Kiwi", "20mg", "medium"), ("Lemon Lime", "20mg", "very_slow"),
      ("Tobacco", "20mg", "slow"), ("Menthol", "20mg", "medium")]),
    ("E-liquid", "Emerald Salts", "Northpoint Distribution", 2.20, 5.49,
     [("Mango Ice", "20mg", "fast"), ("Mango Ice", "10mg", "medium"),
      ("Grape", "20mg", "slow"), ("Cherry Cola", "20mg", "very_slow"),
      ("Pineapple Ice", "20mg", "medium"), ("Mixed Berry", "20mg", "medium"),
      ("Cool Mint", "20mg", "slow"), ("Banana Ice", "20mg", "very_slow")]),
    ("E-liquid", "Kestrel Shortfill 50ml", "Harbour Vape Supplies", 6.50, 14.99,
     [("Strawberry Custard", "0mg", "slow"), ("Tobacco Caramel", "0mg", "very_slow"),
      ("Blackcurrant Ice", "0mg", "slow"), ("Apple Ice", "0mg", "very_slow")]),
    ("Pod kit", "Atlas", "Northpoint Distribution", 11.50, 24.99,
     [("Pro Kit", "Black", "medium"), ("Pro Kit", "Blue", "slow"),
      ("Mini Kit", "Silver", "slow"), ("Mini Kit", "Pink", "very_slow")]),
    ("Pod kit", "Corrib", "Greenline Wholesale", 13.00, 29.99,
     [("X Kit", "Graphite", "medium"), ("X Kit", "Green", "slow")]),
    ("Pods & coils", "Atlas", "Northpoint Distribution", 4.20, 9.99,
     [("Pro Pods 2pk", "0.8ohm", "fast"), ("Pro Pods 2pk", "1.2ohm", "medium"),
      ("Mini Pods 3pk", "1.0ohm", "medium")]),
    ("Pods & coils", "Corrib", "Greenline Wholesale", 5.80, 12.99,
     [("X Coils 5pk", "0.6ohm", "medium"), ("X Coils 5pk", "0.9ohm", "slow")]),
    ("Pods & coils", "Shannon", "Harbour Vape Supplies", 6.10, 13.99,
     [("Mesh Coils 5pk", "0.4ohm", "slow"), ("Mesh Coils 5pk", "0.2ohm", "very_slow")]),
]


def build_catalogue(seed: int = 7) -> pd.DataFrame:
    """Return the sample product list with a hidden 'true' demand rate."""
    rng = np.random.default_rng(seed)
    rows = []
    n = 0
    for category, brand, supplier, cost, price, items in _CATALOGUE_SPEC:
        for name, variant, tier in items:
            n += 1
            lo, hi = TIERS[tier]
            rows.append({
                "sku": f"SV{n:03d}",
                "category": category,
                "brand": brand,
                "product": name,
                "variant": variant,
                "supplier": supplier,
                "unit_cost": cost,
                "price": price,
                "target": DEFAULT_TARGET,
                # simulation-only columns
                "base_rate": round(float(rng.uniform(lo, hi)), 2),
                "trend": round(float(rng.choice([0.97, 1.0, 1.0, 1.0, 1.03])), 2),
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
    return df


def season_factor(week: int, christmas_week: int) -> float:
    """Demand multiplier: a bump in the run-up to Christmas, a dip after it."""
    d = week - christmas_week
    if -3 <= d <= 0:
        return 1.35
    if 1 <= d <= 2:
        return 0.8
    return 1.0


def simulate_demand(products: pd.DataFrame, weeks: int, seed: int = 42,
                    christmas_week: int = 9) -> np.ndarray:
    """Weekly customer demand per product, shape (weeks, n_products).

    Demand is what customers *want* to buy. Sales can be lower when the
    product is out of stock (lost sales).
    """
    rng = np.random.default_rng(seed)
    base = products["base_rate"].to_numpy(dtype=float)
    trend = products["trend"].to_numpy(dtype=float)
    demand = np.zeros((weeks, len(products)), dtype=int)
    for w in range(weeks):
        rate = base * trend ** w * season_factor(w, christmas_week)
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
