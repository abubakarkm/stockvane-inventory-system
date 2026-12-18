import numpy as np

from stockvane.data import HISTORY_WEEKS, build_catalogue, initial_stock, simulate_demand
from stockvane.engine import (compare_policies, order_up_to, product_insights,
                              recommend_target, run_week, simulate)


def test_cannot_sell_more_than_stock():
    sold, lost, closing = run_week(np.array([3, 5]), np.array([5, 2]))
    assert sold.tolist() == [3, 2]
    assert lost.tolist() == [2, 0]
    assert closing.tolist() == [0, 3]


def test_order_up_to_target():
    assert order_up_to(np.array([1, 0, 5]), np.array([3, 3, 3])).tolist() == [2, 3, 0]


def test_slow_seller_gets_low_target():
    target, _ = recommend_target(np.array([0, 0, 0, 0]), np.array([4, 4, 4, 4]))
    assert target == 1


def test_stockouts_raise_target():
    plain, _ = recommend_target(np.array([3, 3, 3, 3]), np.array([1, 1, 1, 1]))
    capped, _ = recommend_target(np.array([3, 3, 3, 3]), np.array([0, 0, 0, 0]))
    assert capped > plain


def test_smart_policy_loses_fewer_sales():
    p = build_catalogue()
    d = simulate_demand(p, 52)
    s = initial_stock(p)
    table = compare_policies(p, d, s)
    lost = table.loc["Lost sales (units)"]
    assert lost.iloc[1] < lost.iloc[0]


def test_insights_cover_every_product():
    p = build_catalogue()
    d = simulate_demand(p, HISTORY_WEEKS)
    h = simulate(p, d, initial_stock(p), "manual")
    ins = product_insights(h, p)
    assert len(ins) == len(p)
    assert set(ins["status"]) <= {"Out of stock", "Low", "Overstock", "OK"}


def test_forecast_beats_moving_average():
    from stockvane.forecast import run_forecast
    p = build_catalogue()
    d = simulate_demand(p, HISTORY_WEEKS)
    h = simulate(p, d, initial_stock(p), "manual")
    D = (h.pivot(index="week", columns="sku", values="sold")
         + h.pivot(index="week", columns="sku", values="lost"))[p["sku"]].to_numpy()
    r = run_forecast(D, p["sku"].to_numpy(), p["category"].to_numpy(), p["price"].to_numpy())
    assert r.accuracy["mae_model"] < r.accuracy["mae_naive"]
    assert (r.table["fc_low"] <= r.table["fc_next"]).all()
    assert (r.table["fc_next"] <= r.table["fc_high"]).all()


def test_epos_sales_import_matches_by_barcode_and_name():
    import pandas as pd
    from stockvane.imports import parse_products, parse_sales, PRODUCTS_TEMPLATE
    p = build_catalogue()
    raw = pd.DataFrame({"Barcode": [p["barcode"][0], "", ""],
                        "Product": ["", "Maryliq Peach Ice 20mg", "Unknown thing"],
                        "Units sold": [4, 2, 1]})
    sales, unmatched = parse_sales(raw, p)
    assert dict(zip(sales["sku"], sales["qty"]))[p["sku"][0]] == 4
    assert len(sales) == 2 and len(unmatched) == 1
    updates, new = parse_products(PRODUCTS_TEMPLATE, p)
    assert len(updates) == 1 and len(new) == 1
