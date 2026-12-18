"""Machine learning demand forecasting.

Weekly demand (units sold + missed sales logged by staff) is first adjusted
for the retail calendar (Christmas run-up, January dip, summer lift), so the
model sees the underlying sales level of each product. A gradient-boosted
model trained across all products then predicts next week's level from
recent sales, longer-term averages, volatility and product attributes. Two
quantile models give a likely range (10th to 90th percentile). Forecasts are
put back on the calendar and rolled forward for the next 4 weeks.

The model is back-tested on the most recent 8 weeks against the simple
4-week moving average that a shop would typically use.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from .data import season_factor

MIN_HISTORY = 12     # weeks of history needed before the first training row
HORIZON = 4          # weeks ahead to forecast
BACKTEST_WEEKS = 8   # most recent weeks held out to measure accuracy


def _features(A: np.ndarray, t: int, cat: np.ndarray, price: np.ndarray) -> np.ndarray:
    """Feature rows for predicting week t (all products) from adjusted demand A."""
    past = A[:t]
    return np.column_stack([
        past[-1], past[-2], past[-4:].mean(0), past[-8:].mean(0), past[-12:].mean(0),
        past[-26:].mean(0), past.mean(0), past[-4:].std(0), cat, price,
    ])


def _training_set(A, cat, price, last_week):
    X, y = [], []
    for t in range(MIN_HISTORY, last_week):
        X.append(_features(A, t, cat, price))
        y.append(A[t])
    return np.vstack(X), np.concatenate(y)


def _fit(X, y, quantiles: bool = True):
    common = dict(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                  min_samples_leaf=40, random_state=0)
    point = HistGradientBoostingRegressor(loss="poisson", **common).fit(X, y)
    if not quantiles:
        return point, None, None
    low = HistGradientBoostingRegressor(loss="quantile", quantile=0.1, **common).fit(X, y)
    high = HistGradientBoostingRegressor(loss="quantile", quantile=0.9, **common).fit(X, y)
    return point, low, high


@dataclass
class ForecastResult:
    table: pd.DataFrame       # one row per product: next-week forecast and range
    path: pd.DataFrame        # long table: sku, week, forecast, low, high
    accuracy: dict            # back-test summary


def run_forecast(D: np.ndarray, skus: np.ndarray, category: np.ndarray,
                 price: np.ndarray) -> ForecastResult:
    """Train on weekly demand matrix D (weeks x products) and forecast ahead."""
    D = D.astype(float)
    weeks = D.shape[0]
    sf = np.array([season_factor(t) for t in range(weeks + HORIZON)])
    A = D / sf[:weeks, None]
    cat = pd.Categorical(category).codes.astype(float)
    price = price.astype(float)

    # --- back-test: train on older weeks, predict each held-out recent week
    cut = weeks - BACKTEST_WEEKS
    point_b, _, _ = _fit(*_training_set(A, cat, price, cut), quantiles=False)
    model_err, naive_err = [], []
    for t in range(cut, weeks):
        pred = point_b.predict(_features(A, t, cat, price)) * sf[t]
        model_err.append(np.abs(pred - D[t]).mean())
        naive_err.append(np.abs(D[t - 4:t].mean(0) - D[t]).mean())
    mae_model, mae_naive = float(np.mean(model_err)), float(np.mean(naive_err))
    accuracy = {
        "mae_model": mae_model,
        "mae_naive": mae_naive,
        "improvement_pct": (mae_naive - mae_model) / mae_naive * 100 if mae_naive else 0.0,
        "weeks_tested": BACKTEST_WEEKS,
    }

    # --- final model on all history, forecast recursively
    point, low, high = _fit(*_training_set(A, cat, price, weeks))
    ext = A.copy()
    rows = []
    for h in range(HORIZON):
        t = weeks + h
        F = _features(ext, t, cat, price)
        p = np.clip(point.predict(F), 0, None)
        lo = np.minimum(np.clip(low.predict(F), 0, None), p)
        hi = np.maximum(high.predict(F), p)
        ext = np.vstack([ext, p])
        rows.append(pd.DataFrame({"sku": skus, "week": t, "forecast": p * sf[t],
                                  "low": lo * sf[t], "high": hi * sf[t]}))
    path = pd.concat(rows, ignore_index=True)

    nxt = path[path["week"] == weeks].set_index("sku")
    month = path.groupby("sku")["forecast"].sum()
    table = pd.DataFrame({
        "sku": skus,
        "fc_next": nxt.loc[skus, "forecast"].to_numpy(),
        "fc_low": nxt.loc[skus, "low"].to_numpy(),
        "fc_high": nxt.loc[skus, "high"].to_numpy(),
        "fc_4w": month.loc[skus].to_numpy(),
    })
    table["fc_low"] = np.floor(table["fc_low"])
    table["fc_high"] = np.ceil(table["fc_high"])
    table["ai_target"] = np.maximum(1, table["fc_high"]).astype(int)
    return ForecastResult(table=table, path=path, accuracy=accuracy)
