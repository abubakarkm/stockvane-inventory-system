"""Inventory logic: weekly stock movement, reorder quantities, smart targets
and the manual-vs-Stockvane comparison.

Everything here is plain pandas/numpy so it can be tested without the UI.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .data import DEFAULT_TARGET

WINDOW = 4          # weeks of sales used for averages and targets (about a month)
SERVICE_Z = 1.28    # safety factor, roughly a 90% chance of not running out
COVER_ALERT = 8     # weeks of cover above which stock counts as overstock


# ---------------------------------------------------------------- basics

def run_week(opening: np.ndarray, demand: np.ndarray):
    """One week of trading. You can't sell what isn't on the shelf."""
    sold = np.minimum(opening, demand)
    lost = demand - sold
    closing = opening - sold
    return sold, lost, closing


def order_up_to(closing: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Order enough to bring each product back up to its target."""
    return np.maximum(0, np.asarray(target) - np.asarray(closing)).astype(int)


def speed_class(avg_per_week: float) -> str:
    if avg_per_week >= 4:
        return "Fast"
    if avg_per_week >= 1.5:
        return "Medium"
    if avg_per_week >= 0.3:
        return "Slow"
    return "Very slow"


def recommend_target(sold_window: np.ndarray, closing_window: np.ndarray) -> tuple[int, str]:
    """Suggest a target stock level from recent weekly sales.

    target = average weekly sales + safety buffer (1.28 x variation),
    plus 1 if the product ran out recently, because a stockout hides
    how much could have been sold.
    """
    sold_window = np.asarray(sold_window, dtype=float)
    if len(sold_window) == 0:
        return DEFAULT_TARGET, "No sales history yet"
    mean = sold_window.mean()
    std = sold_window.std()
    ran_out = int((np.asarray(closing_window) == 0).sum())
    if mean == 0:
        return 1, f"No sales in {len(sold_window)} weeks: keep just 1"
    target = math.ceil(mean + SERVICE_Z * std)
    reason = f"Sells ~{mean:.1f}/week"
    if ran_out:
        # Sales were capped by empty shelves, so real demand is higher than
        # what was sold. Scale up by 25% per stockout week, plus 1 spare.
        uplifted = math.ceil(mean * (1 + 0.25 * ran_out))
        target = max(target, uplifted) + 1
        reason += f", ran out {ran_out}x in {len(sold_window)} weeks (real demand likely higher)"
    return max(1, int(target)), reason


# ------------------------------------------------------------- simulation

def simulate(products: pd.DataFrame, demand: np.ndarray, start_stock: np.ndarray,
             policy: str = "manual", weeks: int | None = None,
             warmup: int = WINDOW) -> pd.DataFrame:
    """Run a whole stock policy over the demand series.

    policy="manual": keep a fixed target of 3 for every product.
    policy="smart":  after a warm-up, recalculate each product's target every
                     week from its own recent sales (the Stockvane method).

    Orders placed at the end of a week arrive before the next week opens.
    Returns one row per product per week.
    """
    weeks = weeks or demand.shape[0]
    n = len(products)
    skus = products["sku"].to_numpy()
    target = np.full(n, DEFAULT_TARGET, dtype=int)
    stock = start_stock.copy()
    incoming = np.zeros(n, dtype=int)
    sold_hist, closing_hist, rows = [], [], []

    for w in range(weeks):
        opening = stock + incoming
        sold, lost, closing = run_week(opening, demand[w])
        sold_hist.append(sold)
        closing_hist.append(closing)

        if policy == "smart" and w + 1 >= warmup:
            s = np.array(sold_hist[-WINDOW:])
            c = np.array(closing_hist[-WINDOW:])
            target = np.array([recommend_target(s[:, i], c[:, i])[0] for i in range(n)])

        ordered = order_up_to(closing, target)
        rows.append(pd.DataFrame({
            "week": w, "sku": skus, "opening": opening, "delivered": incoming,
            "demand": demand[w], "sold": sold, "lost": lost, "closing": closing,
            "target": target, "ordered": ordered,
        }))
        stock, incoming = closing, ordered

    return pd.concat(rows, ignore_index=True)


def summarise(history: pd.DataFrame, products: pd.DataFrame) -> dict:
    """Headline numbers for a simulated policy."""
    h = history.merge(products[["sku", "unit_cost", "price"]], on="sku")
    weeks = h["week"].nunique()
    demand = h["demand"].sum()
    avg_value = float((h["closing"] * h["unit_cost"]).sum() / weeks)
    cogs = float((h["sold"] * h["unit_cost"]).sum())
    return {
        "Gross profit (€)": round(float((h["sold"] * (h["price"] - h["unit_cost"])).sum()), 2),
        "Stock turns (per year)": round(cogs / avg_value * 52 / weeks, 1) if avg_value else 0.0,
        "Stockouts (product-weeks with lost sales)": int((h["lost"] > 0).sum()),
        "Lost sales (units)": int(h["lost"].sum()),
        "Lost revenue (€)": round(float((h["lost"] * h["price"]).sum()), 2),
        "Fill rate (%)": round(100 * h["sold"].sum() / demand, 1) if demand else 100.0,
        "Avg units on shelf": round(h.groupby("week")["closing"].sum().mean(), 1),
        "Avg stock value at cost (€)": round(avg_value, 2),
    }


def compare_policies(products, demand, start_stock, weeks=None) -> pd.DataFrame:
    """Manual rule vs Stockvane on exactly the same customer demand."""
    manual = summarise(simulate(products, demand, start_stock, "manual", weeks), products)
    smart = summarise(simulate(products, demand, start_stock, "smart", weeks), products)
    df = pd.DataFrame({"Manual (fixed target 3)": manual, "Stockvane (smart targets)": smart})
    df["Change"] = [
        f"{b - a:+.1f} pts" if "(%)" in name else _pct(a, b)
        for name, a, b in zip(df.index, df.iloc[:, 0], df.iloc[:, 1])
    ]
    return df


def fmt_number(v: float) -> str:
    v = float(v)
    if v.is_integer():
        return f"{v:,.0f}"
    return f"{v:,.1f}" if abs(v) < 100 else f"{v:,.2f}"


def _pct(a, b) -> str:
    if a == 0:
        return "—"
    return f"{(b - a) / a * 100:+.0f}%"


# --------------------------------------------------------------- insights

def product_insights(history: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Per-product view at the latest week: stock, averages, status, suggestion."""
    last_week = history["week"].max()
    recent = history[history["week"] > last_week - WINDOW]
    out = []
    for _, p in products.iterrows():
        h = history[history["sku"] == p["sku"]].sort_values("week")
        r = recent[recent["sku"] == p["sku"]].sort_values("week")
        stock = int(h["closing"].iloc[-1])
        sold_1w = int(h["sold"].iloc[-1])
        sold_2w = int(h["sold"].iloc[-2:].sum())
        sold_4w = int(h["sold"].iloc[-WINDOW:].sum())
        avg = sold_4w / min(WINDOW, len(h))
        prev_2w = int(h["sold"].iloc[-4:-2].sum()) if len(h) >= 4 else 0
        cover = stock / avg if avg > 0 else math.inf
        suggested, reason = recommend_target(r["sold"].to_numpy(), r["closing"].to_numpy())
        target = int(p["target"])

        if stock == 0:
            status = "Out of stock"
        elif stock < target:
            status = "Low"
        elif cover > COVER_ALERT and stock > target:
            status = "Overstock"
        else:
            status = "OK"

        out.append({
            "sku": p["sku"],
            "name": f'{p["brand"]} {p["product"]} {p["variant"]}',
            "category": p["category"],
            "supplier": p["supplier"],
            "stock": stock,
            "target": target,
            "status": status,
            "sold_1w": sold_1w,
            "sold_2w": sold_2w,
            "sold_4w": sold_4w,
            "avg_per_week": round(avg, 2),
            "trend": _trend(sold_2w, prev_2w),
            "weeks_cover": round(cover, 1) if math.isfinite(cover) else None,
            "speed": _speed_label(avg, int((r["closing"] == 0).sum())),
            "suggested_target": suggested,
            "reason": reason,
            "stock_value": round(stock * p["unit_cost"], 2),
        })
    return pd.DataFrame(out)


def _speed_label(avg: float, ran_out: int) -> str:
    """Speed class, flagging products whose sales are capped by empty shelves."""
    if ran_out >= 2 and avg >= 2:
        return "Fast (stock-limited)"
    return speed_class(avg)


def _trend(recent: int, previous: int) -> str:
    if recent == previous:
        return "→ steady"
    if previous == 0:
        return "↑ up"
    change = (recent - previous) / previous
    if change >= 0.25:
        return "↑ up"
    if change <= -0.25:
        return "↓ down"
    return "→ steady"


def order_list(insights: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """What to order this week, using each product's current target."""
    df = insights.copy()
    df["order_qty"] = order_up_to(df["stock"].to_numpy(), df["target"].to_numpy())
    df = df[df["order_qty"] > 0].merge(products[["sku", "unit_cost"]], on="sku")
    df["line_cost"] = (df["order_qty"] * df["unit_cost"]).round(2)
    return df[["supplier", "sku", "name", "stock", "target", "order_qty", "unit_cost", "line_cost"]]


def order_message(supplier: str, lines: pd.DataFrame, shop_name: str = "the shop") -> str:
    """Plain-text order ready to paste into WhatsApp or email."""
    msg = [f"Hi {supplier}, please send the following order for {shop_name}:", ""]
    for _, r in lines.iterrows():
        msg.append(f"- {r['name']} ({r['sku']}) x {int(r['order_qty'])}")
    msg += ["", f"Total items: {int(lines['order_qty'].sum())}", "Thanks!"]
    return "\n".join(msg)
