"""Stockvane: retail inventory and reorder optimisation (Streamlit app).

Run locally:  streamlit run app.py
"""

from __future__ import annotations

from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stockvane.data import (FUTURE_WEEKS, HISTORY_WEEKS, SUPPLIERS, initial_stock,
                            load_products, simulate_demand, week_label, week_start)
from stockvane.engine import (compare_policies, fmt_number, order_list, order_message,
                              order_up_to, product_insights, run_week, simulate)
from stockvane.forecast import run_forecast
from stockvane.imports import (PRODUCTS_TEMPLATE, ean13, parse_products, parse_sales)

st.set_page_config(page_title="Stockvane", page_icon="📦", layout="wide")

GREEN, AMBER, GREY = "#2e7d6b", "#e0a040", "#9aa5a1"
STATUS_ICON = {"Out of stock": "🔴", "Low": "🟠", "Overstock": "🟣", "OK": "🟢"}

st.markdown(
    f"""
<style>
/* Clickable KPI cards: an HTML card with an invisible button stretched over it */
div[class*="st-key-cardbox_"] {{ position: relative; }}
div[class*="st-key-cardbtn_"] {{ position: absolute; inset: 0; z-index: 5; margin: 0; }}
div[class*="st-key-cardbtn_"] div,
div[class*="st-key-cardbtn_"] button {{ height: 100%; width: 100%; }}
div[class*="st-key-cardbtn_"] button {{ opacity: 0; cursor: pointer; border: none; }}
.kcard {{
    min-height: 140px; padding: 16px 18px; border-radius: 14px; background: #ffffff;
    border: 1px solid #e2e6e4; box-shadow: 0 1px 2px rgba(0,0,0,.04); transition: all .15s ease;
}}
div[class*="st-key-cardbox_"]:hover .kcard {{
    border-color: {GREEN}; box-shadow: 0 6px 16px rgba(46,125,107,.15); transform: translateY(-2px);
}}
.kcard.selected {{ background: #eef6f3; border: 2px solid {GREEN}; }}
.kcard .kt {{ font-size: 0.9rem; color: #55625e; }}
.kcard .kv {{ font-size: 2.1rem; font-weight: 600; color: #1f2a27; line-height: 1.25; margin: 6px 0 4px; }}
.kcard .ks {{ font-size: 0.85rem; color: #6b7672; }}
.kbanner {{
    padding: 14px 18px; border-radius: 12px; font-size: 0.98rem; line-height: 1.45;
    transition: all .15s ease; min-height: 78px; margin-top: 10px;
}}
.kbanner.warn {{ background: #fff7e6; color: #7a5200; border: 1px solid #f3dfb2; }}
.kbanner.ai {{ background: #eaf2fb; color: #1d4f8a; border: 1px solid #cfe0f3; }}
.kbanner .go {{ font-weight: 600; text-decoration: underline; white-space: nowrap; }}
div[class*="st-key-cardbox_"]:hover .kbanner {{ box-shadow: 0 6px 16px rgba(0,0,0,.08); transform: translateY(-1px); }}
.kbanner.selected {{ outline: 2px solid {GREEN}; }}
.kcard .up {{ color: #1e8e5a; font-weight: 600; }}
.kcard .down {{ color: #c0392b; font-weight: 600; }}
/* Tidy headings */
h1, h2, h3 {{ letter-spacing: -0.01em; }}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ state

def reset_demo() -> None:
    products = load_products()
    demand = simulate_demand(products, HISTORY_WEEKS + FUTURE_WEEKS)
    start = initial_stock(products)
    st.session_state.products = products
    st.session_state.demand = demand
    st.session_state.start_stock = start
    # The past year is run the "manual" way: keep about 3 of everything.
    history = simulate(products, demand, start, "manual", HISTORY_WEEKS)
    history["epos_sold"] = np.nan   # units sold according to an imported EPOS report
    history["shrink"] = 0           # units missing at count (theft, damage, mistakes)
    st.session_state.history = history
    # Untouched copies used by the Manual vs Stockvane comparison
    st.session_state.base = (products.copy(), demand.copy(), start.copy())
    st.session_state.categories = sorted(products["category"].unique())
    st.session_state.scan_counts = {}
    st.session_state.last_scan = None
    st.session_state.approved = None
    st.session_state.auto_mode = False
    st.session_state.ai_autopilot = False
    st.session_state.dash_view = "Out of stock"


if "history" not in st.session_state:
    reset_demo()
if st.session_state.get("flash"):
    st.toast(st.session_state.pop("flash"), icon="✅")

products: pd.DataFrame = st.session_state.products
history: pd.DataFrame = st.session_state.history
current_week = int(history["week"].max())


@st.cache_data(show_spinner="Training the AI forecasting model…")
def get_forecast(D: np.ndarray, skus: np.ndarray, cats: np.ndarray, prices: np.ndarray):
    return run_forecast(D, skus, cats, prices)


def demand_matrix(hist: pd.DataFrame, prods: pd.DataFrame) -> np.ndarray:
    """Weekly demand per product = units sold + missed sales logged by staff."""
    h = hist.assign(demand_obs=hist["sold"] + hist["lost"])
    return h.pivot(index="week", columns="sku", values="demand_obs")[prods["sku"]].to_numpy()


fc = get_forecast(demand_matrix(history, products), products["sku"].to_numpy(),
                  products["category"].to_numpy(), products["price"].to_numpy())

insights = product_insights(history, products).merge(fc.table, on="sku")
insights["suggested_target"] = insights["ai_target"]
insights["reason"] = [
    f"AI forecast: about {n:.0f} next week (likely {lo:.0f}–{hi:.0f}). "
    f"Target covers the top of that range."
    for n, lo, hi in zip(insights["fc_next"], insights["fc_low"], insights["fc_high"])
]
insights = insights.merge(products[["sku", "barcode"]], on="sku")
orders = order_list(insights, products)


# ------------------------------------------------------- product changes

def add_products(new: pd.DataFrame, opening_stock: int = 0) -> int:
    """Add products to the catalogue, with empty history and demo demand."""
    prods = st.session_state.products
    nxt = int(prods["sku"].str.extract(r"(\d+)")[0].astype(int).max()) + 1
    new = new.copy().reset_index(drop=True)
    nums = list(range(nxt, nxt + len(new)))
    new["sku"] = [f"SV{n:03d}" for n in nums]
    if "barcode" not in new:
        new["barcode"] = ""
    new["barcode"] = [b if isinstance(b, str) and b.strip() not in ("", "nan", "None")
                      else ean13(n) for b, n in zip(new["barcode"], nums)]
    defaults = {"brand": "", "variant": "", "category": "Other", "supplier": "Unassigned",
                "unit_cost": 0.0, "price": 0.0, "target": 3, "base_rate": 1.0,
                "trend": 1.0, "tier": "medium"}
    for col, val in defaults.items():
        if col not in new:
            new[col] = val
        new[col] = new[col].fillna(val)
    new["target"] = pd.to_numeric(new["target"], errors="coerce").fillna(3).astype(int)
    st.session_state.products = pd.concat([prods, new[prods.columns]], ignore_index=True)

    demand = st.session_state.demand
    extra = np.random.default_rng(len(prods)).poisson(1.0, size=(demand.shape[0], len(new)))
    st.session_state.demand = np.hstack([demand, extra])
    st.session_state.start_stock = np.append(st.session_state.start_stock,
                                             np.zeros(len(new), dtype=int))

    hist = st.session_state.history
    weeks = sorted(hist["week"].unique())
    rows = pd.DataFrame([(w, sku) for w in weeks for sku in new["sku"]], columns=["week", "sku"])
    for col in ["opening", "delivered", "demand", "sold", "lost", "closing", "ordered", "shrink"]:
        rows[col] = 0
    rows["target"] = rows["sku"].map(dict(zip(new["sku"], new["target"])))
    rows["epos_sold"] = np.nan
    last = rows["week"] == weeks[-1]
    rows.loc[last, ["opening", "closing"]] = opening_stock
    st.session_state.history = pd.concat([hist, rows[hist.columns]], ignore_index=True)
    for c in new["category"].unique():
        if c not in st.session_state.categories:
            st.session_state.categories.append(c)
    return len(new)


def remove_products(skus) -> None:
    prods = st.session_state.products
    keep = ~prods["sku"].isin(skus)
    st.session_state.products = prods[keep].reset_index(drop=True)
    st.session_state.demand = st.session_state.demand[:, keep.to_numpy()]
    st.session_state.start_stock = st.session_state.start_stock[keep.to_numpy()]
    hist = st.session_state.history
    st.session_state.history = hist[~hist["sku"].isin(skus)].reset_index(drop=True)


def update_products(updates: pd.DataFrame) -> None:
    prods = st.session_state.products.set_index("sku")
    cols = [c for c in updates.columns if c in prods.columns and c != "sku"]
    upd = updates.set_index("sku")
    upd = upd[upd.index.isin(prods.index)]
    for c in cols:
        prods.loc[upd.index, c] = upd[c].to_numpy()
    st.session_state.products = prods.reset_index()


def apply_counts(counts: dict) -> None:
    """Record shelf counts for this week. If EPOS sales were imported, the gap
    between expected and counted stock is recorded as shrinkage."""
    h = st.session_state.history
    wk = int(h["week"].max())
    for sku, count in counts.items():
        mask = (h["week"] == wk) & (h["sku"] == sku)
        if not mask.any():
            continue
        opening = int(h.loc[mask, "opening"].iloc[0])
        epos = h.loc[mask, "epos_sold"].iloc[0]
        count = int(count)
        if pd.notna(epos):
            sold = min(int(epos), opening)
            h.loc[mask, "shrink"] = max(0, opening - sold - count)
        else:
            sold = max(0, opening - count)
            h.loc[mask, "shrink"] = 0
        h.loc[mask, "sold"] = sold
        h.loc[mask, "closing"] = count
    st.session_state.history = h


def find_by_code(code: str):
    code = str(code).strip()
    prods = st.session_state.products
    hit = prods[(prods["barcode"].astype(str) == code) | (prods["sku"].str.lower() == code.lower())]
    return None if hit.empty else hit.iloc[0]


def simulate_next_week() -> None:
    """Deliver the approved order, then run a week of (simulated) customer demand."""
    hist = st.session_state.history
    w = int(hist["week"].max()) + 1
    if w >= st.session_state.demand.shape[0]:
        st.toast("End of the simulated period. Reset the demo to start again.")
        return
    prods = st.session_state.products
    if st.session_state.ai_autopilot:
        ai = fc.table.set_index("sku").loc[prods["sku"], "ai_target"].to_numpy()
        prods = prods.assign(target=ai)
        st.session_state.products = prods
    last = hist[hist["week"] == w - 1].set_index("sku").loc[prods["sku"]]
    closing_prev = last["closing"].to_numpy()

    if st.session_state.auto_mode or st.session_state.ai_autopilot:
        delivered = order_up_to(closing_prev, prods["target"].to_numpy())
    elif st.session_state.approved is not None:
        delivered = st.session_state.approved
    else:
        delivered = np.zeros(len(prods), dtype=int)

    opening = closing_prev + delivered
    demand = st.session_state.demand[w]
    sold, lost, closing = run_week(opening, demand)
    target = prods["target"].to_numpy()
    new_rows = pd.DataFrame({
        "week": w, "sku": prods["sku"].to_numpy(), "opening": opening,
        "delivered": delivered, "demand": demand, "sold": sold, "lost": lost,
        "closing": closing, "target": target, "ordered": order_up_to(closing, target),
        "epos_sold": np.nan, "shrink": 0,
    })
    st.session_state.history = pd.concat([hist, new_rows], ignore_index=True)
    st.session_state.approved = None


# ---------------------------------------------------------------- helpers

LABELS = {
    "status": "Status", "name": "Product", "category": "Category", "supplier": "Supplier",
    "stock": "In stock", "target": "Target", "suggested_target": "AI target",
    "sold_1w": "Sold (1 week)", "sold_2w": "Sold (2 weeks)", "sold_4w": "Sold (4 weeks)",
    "avg_per_week": "Avg / week", "trend": "Trend", "speed": "Speed",
    "weeks_cover": "Weeks of stock", "stock_value": "Stock value (€)", "order_qty": "Order qty",
    "unit_cost": "Unit cost (€)", "price": "Price (€)", "line_cost": "Line cost (€)",
    "sold": "Sold this week", "lost": "Missed sales", "revenue": "Revenue (€)",
    "excess_units": "Excess units", "reason": "Why", "fc_next": "Forecast next week",
    "fc_range": "Likely range", "fc_4w": "Forecast next 4 weeks", "risk": "Risk",
}


def show_table(df: pd.DataFrame, columns: list[str]) -> None:
    view = df[columns].rename(columns=LABELS)
    st.dataframe(view, hide_index=True, width="stretch")


def status_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["status"] = df["status"].map(lambda s: f"{STATUS_ICON[s]} {s}")
    return df


def choose(label: str, options: list[str], key: str, default: str | None = None) -> str:
    """Click-only option picker (no typing). Falls back to the first option."""
    default = default or options[0]
    value = st.segmented_control(label, options, default=default, key=key)
    return value or default


def filter_bar(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Search box + click-only category filter used above product lists."""
    text = st.text_input("Search products", placeholder="Type a name or scan a barcode, e.g. Pineapple, Elfliq, XROS",
                         key=f"{key}_search")
    cat = choose("Category", ["All"] + sorted(df["category"].unique()), key=f"{key}_cat")
    if text:
        hit = df["name"].str.contains(text, case=False, na=False, regex=False)
        if "barcode" in df:
            hit |= df["barcode"].astype(str) == text.strip()
        df = df[hit]
    if cat != "All":
        df = df[df["category"] == cat]
    return df


def card(key: str, title: str, value: str, sub: str = "", selected: bool = False) -> bool:
    """A KPI card that is clickable as a whole."""
    with st.container(key=f"cardbox_{key}"):
        st.markdown(
            f"<div class='kcard{' selected' if selected else ''}'>"
            f"<div class='kt'>{title}</div><div class='kv'>{value}</div>"
            f"<div class='ks'>{sub}</div></div>",
            unsafe_allow_html=True,
        )
        return st.button(f"Open {title}", key=f"cardbtn_{key}", width="stretch")


def banner(key: str, html: str, kind: str, selected: bool = False) -> bool:
    """A clickable alert banner."""
    with st.container(key=f"cardbox_{key}"):
        st.markdown(f"<div class='kbanner {kind}{' selected' if selected else ''}'>{html}</div>",
                    unsafe_allow_html=True)
        return st.button(f"Open {key}", key=f"cardbtn_{key}", width="stretch")


def info_card(col, title: str, value: str, sub: str = "") -> None:
    with col.container(border=True):
        st.caption(title)
        st.markdown(f"<div style='font-size:1.8rem;font-weight:600'>{value}</div>",
                    unsafe_allow_html=True)
        if sub:
            st.caption(sub)


# ---------------------------------------------------------------- sidebar

PAGES = ["📊 Dashboard", "📈 Sales history", "🔮 AI forecast", "🧾 Weekly order",
         "✏️ Stock count", "📥 Import data", "🗂️ Products", "🎯 Smart targets", "🔍 Product insights", "📦 Overstock",
         "⚖️ Manual vs Stockvane", "ℹ️ About"]

with st.sidebar:
    st.title("📦 Stockvane")
    st.caption("Retail inventory & reorder optimisation")
    page = st.radio("Go to", PAGES, label_visibility="collapsed")

    st.divider()
    st.markdown(f"**This week:** {week_label(current_week)}")
    st.session_state.auto_mode = st.toggle(
        "Auto-approve orders", value=st.session_state.auto_mode,
        help="Each week, the suggested order is approved and delivered automatically.")
    st.session_state.ai_autopilot = st.toggle(
        "AI autopilot", value=st.session_state.ai_autopilot,
        help="Each week, targets are updated from the AI forecast and the order is placed automatically.")
    if st.button("▶ Simulate next week", width="stretch", type="primary"):
        simulate_next_week()
        st.rerun()
    if st.button("↺ Reset demo", width="stretch"):
        reset_demo()
        st.rerun()
    st.caption("Demo: real product range; suppliers, costs, stock and sales are simulated.")


# -------------------------------------------------------------- dashboard

if page == "📊 Dashboard":
    st.header("Dashboard")
    st.caption(f"{week_label(current_week)} · Click any card to see the products behind it.")
    this_week = history[history["week"] == current_week].merge(
        products[["sku", "price", "unit_cost"]], on="sku")
    prev_week = history[history["week"] == current_week - 1]
    out_df = insights[insights["status"] == "Out of stock"]
    low_df = insights[insights["status"] == "Low"]
    sold_now, sold_prev = int(this_week["sold"].sum()), int(prev_week["sold"].sum())
    diff = sold_now - sold_prev
    trend_txt = (f"<span class='up'>▲ {diff}</span> vs last week" if diff > 0 else
                 f"<span class='down'>▼ {abs(diff)}</span> vs last week" if diff < 0
                 else "Same as last week")

    cards = [
        ("All products", "📦 Products", f"{len(products)}", "In the range"),
        ("Out of stock", "🔴 Out of stock", f"{len(out_df)}", "Nothing on the shelf"),
        ("Low stock", "🟠 Low stock", f"{len(low_df)}", "Below target"),
        ("Sold this week", "🛒 Sold this week", f"{sold_now}", trend_txt),
        ("Stock value", "💶 Stock value", f"€{insights['stock_value'].sum():,.0f}", "At cost price"),
    ]
    cols = st.columns(5)
    for col, (view, title, value, sub) in zip(cols, cards):
        with col:
            if card(view.replace(" ", "_"), title, value, sub,
                    selected=st.session_state.dash_view == view):
                st.session_state.dash_view = view
                st.rerun()

    lost = int(this_week["lost"].sum())
    risk_df = insights[insights["stock"] < insights["fc_next"].round()]
    a1, a2 = st.columns(2)
    with a1:
        if lost and banner(
                "missed",
                f"⚠️ <b>{lost} sales missed this week</b> because products were out of stock "
                f"(≈ €{(this_week['lost'] * this_week['price']).sum():,.0f}). "
                "<span class='go'>See which →</span>",
                "warn", selected=st.session_state.dash_view == "Missed sales"):
            st.session_state.dash_view = "Missed sales"
            st.rerun()
    with a2:
        if banner(
                "risk",
                f"🔮 <b>AI forecast:</b> {len(risk_df)} products are likely to run out next week "
                "without an order. <span class='go'>See which →</span>",
                "ai", selected=st.session_state.dash_view == "At risk next week"):
            st.session_state.dash_view = "At risk next week"
            st.rerun()

    view = st.session_state.dash_view
    st.subheader(view)
    if view == "All products":
        df = filter_bar(insights, "dash_all")
        show_table(status_table(df), ["status", "name", "category", "stock", "target",
                                      "avg_per_week", "speed"])
    elif view == "Out of stock":
        st.caption("Nothing on the shelf. Order quantity brings each product back to its target.")
        df = filter_bar(out_df.assign(order_qty=out_df["target"]), "dash_out")
        show_table(df, ["name", "supplier", "avg_per_week", "target", "order_qty"])
    elif view == "Low stock":
        st.caption("Stock is below target. Order quantity = target − in stock.")
        df = filter_bar(low_df.assign(order_qty=low_df["target"] - low_df["stock"]), "dash_low")
        show_table(df, ["name", "supplier", "stock", "target", "order_qty", "avg_per_week"])
    elif view == "Sold this week":
        sold = this_week.merge(insights[["sku", "name", "category"]], on="sku")
        sold = sold[(sold["sold"] > 0) | (sold["lost"] > 0)].copy()
        sold["revenue"] = (sold["sold"] * sold["price"]).round(2)
        sold = sold.sort_values("sold", ascending=False)
        st.caption(f"{int((sold['sold'] > 0).sum())} products sold · revenue "
                   f"€{sold['revenue'].sum():,.0f}. Missed sales = customers who asked for a "
                   "product that was out of stock.")
        df = filter_bar(sold, "dash_sold")
        show_table(df, ["name", "category", "sold", "lost", "revenue"])
    elif view == "Missed sales":
        miss = this_week[this_week["lost"] > 0].merge(insights[["sku", "name", "category",
                                                                "supplier"]], on="sku")
        miss["missed_value"] = (miss["lost"] * miss["price"]).round(2)
        miss = miss.sort_values("lost", ascending=False).rename(
            columns={"missed_value": "Lost revenue (€)"})
        st.caption("Customers asked for these products this week, but they were out of stock.")
        df = filter_bar(miss, "dash_miss")
        show_table(df, ["name", "supplier", "lost", "Lost revenue (€)"])
    elif view == "At risk next week":
        risk = risk_df.copy()
        risk["fc_range"] = [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(risk["fc_low"], risk["fc_high"])]
        risk["fc_next"] = risk["fc_next"].round(1)
        risk["order_qty"] = (risk["ai_target"] - risk["stock"]).clip(lower=0)
        risk = risk.sort_values("fc_next", ascending=False)
        st.caption("Stock on the shelf is lower than the AI expects to sell next week. "
                   "Order qty brings each product up to its AI target.")
        df = filter_bar(risk, "dash_risk")
        show_table(df, ["name", "supplier", "stock", "fc_next", "fc_range", "suggested_target",
                        "order_qty"])
    else:
        val = insights[insights["stock"] > 0].sort_values("stock_value", ascending=False)
        st.caption("Money currently sitting on the shelves, at cost price.")
        df = filter_bar(val, "dash_val")
        show_table(df, ["name", "category", "stock", "stock_value", "weeks_cover"])

    st.divider()
    left, right = st.columns([3, 2])
    with left:
        recent = history[history["week"] > current_week - 12]
        weekly = recent.groupby("week", as_index=False)[["sold", "lost"]].sum()
        weekly["Week"] = [f"{week_start(w):%d %b}" for w in weekly["week"]]
        weekly = weekly.rename(columns={"sold": "Sold", "lost": "Missed sales"})
        fig = px.bar(weekly, x="Week", y=["Sold", "Missed sales"], barmode="stack",
                     labels={"value": "Units", "variable": "", "Week": "Week starting"},
                     title="Last 12 weeks: units sold vs missed sales",
                     color_discrete_map={"Sold": GREEN, "Missed sales": AMBER})
        st.plotly_chart(fig, width="stretch")
    with right:
        top = insights.nlargest(10, "sold_4w")[["name", "sold_4w"]]
        fig = px.bar(top.sort_values("sold_4w"), x="sold_4w", y="name", orientation="h",
                     title="Best sellers (last 4 weeks)", labels={"sold_4w": "Units", "name": ""},
                     color_discrete_sequence=[GREEN])
        st.plotly_chart(fig, width="stretch")


# ----------------------------------------------------------- sales history

elif page == "📈 Sales history":
    st.header("Sales history")
    st.caption("Shop sales for up to the last 12 months. Choose how to group them.")
    sh = history[history["week"] > current_week - 52].merge(
        products[["sku", "price", "category"]], on="sku").merge(insights[["sku", "name"]], on="sku")
    sh["revenue"] = sh["sold"] * sh["price"]
    sh["missed_value"] = sh["lost"] * sh["price"]
    sh["date"] = pd.to_datetime([week_start(w) for w in sh["week"]])

    period = choose("Group by", ["Weekly", "Every 2 weeks", "Monthly", "Half-yearly", "Yearly"],
                    key="sh_period", default="Monthly")
    c1, c2 = st.columns([1, 2])
    with c1:
        measure = choose("Show", ["Revenue (€)", "Units sold"], key="sh_measure")
    with c2:
        cat = choose("Category", ["All"] + sorted(sh["category"].unique()), key="sh_cat")
    if cat != "All":
        sh = sh[sh["category"] == cat]

    first_week = int(sh["week"].min())
    if period == "Weekly":
        sh["key"] = sh["week"]
        sh["label"] = sh["date"].dt.strftime("%d %b %y")
    elif period == "Every 2 weeks":
        sh["key"] = (sh["week"] - first_week) // 2
        starts = sh.groupby("key")["date"].transform("min")
        sh["label"] = starts.dt.strftime("%d %b %y")
    elif period == "Monthly":
        sh["key"] = sh["date"].dt.year * 12 + sh["date"].dt.month
        sh["label"] = sh["date"].dt.strftime("%b %Y")
    elif period == "Half-yearly":
        sh["key"] = sh["date"].dt.year * 2 + (sh["date"].dt.month > 6)
        sh["label"] = np.where(sh["date"].dt.month <= 6, "Jan–Jun ", "Jul–Dec ") + \
            sh["date"].dt.year.astype(str)
    else:
        sh["key"] = sh["date"].dt.year
        sh["label"] = sh["date"].dt.year.astype(str)

    g = sh.groupby(["key", "label"], as_index=False).agg(
        revenue=("revenue", "sum"), units=("sold", "sum"), missed=("lost", "sum"),
        missed_value=("missed_value", "sum"), weeks=("week", "nunique")).sort_values("key")
    best = (sh.groupby(["key", "name"])["sold"].sum().reset_index()
            .sort_values("sold", ascending=False).drop_duplicates("key").set_index("key")["name"])
    g["best"] = g["key"].map(best)

    weeks_n = sh["week"].nunique()
    k = st.columns(4)
    info_card(k[0], "Revenue", f"€{sh['revenue'].sum():,.0f}", f"Last {weeks_n} weeks")
    info_card(k[1], "Units sold", f"{int(sh['sold'].sum()):,}", f"Last {weeks_n} weeks")
    info_card(k[2], "Average per week", f"€{sh['revenue'].sum() / max(weeks_n, 1):,.0f}", "Revenue")
    info_card(k[3], "Missed sales", f"€{sh['missed_value'].sum():,.0f}",
              f"{int(sh['lost'].sum()):,} units out of stock")

    ycol = "revenue" if measure.startswith("Revenue") else "units"
    fig = px.bar(g, x="label", y=ycol, text_auto=".2s" if ycol == "revenue" else True,
                 labels={"label": "", ycol: measure},
                 title=f"{measure} · {period.lower()}", color_discrete_sequence=[GREEN])
    fig.update_xaxes(type="category")
    st.plotly_chart(fig, width="stretch")
    st.caption("Months, half-years and years are based on each week's start date. "
               "The first and last periods may be partial.")

    table = g.assign(revenue=g["revenue"].round(0), missed_value=g["missed_value"].round(0))
    table = table.rename(columns={"label": "Period", "revenue": "Revenue (€)", "units": "Units sold",
                                  "missed": "Missed sales (units)", "missed_value": "Missed sales (€)",
                                  "weeks": "Weeks", "best": "Best seller"})
    st.dataframe(table.drop(columns="key"), hide_index=True, width="stretch")


# ------------------------------------------------------------- ai forecast

elif page == "🔮 AI forecast":
    st.header("AI demand forecast")
    st.caption("A machine learning model predicts how many of each product customers will want "
               "over the next 4 weeks, with a likely range.")
    acc = fc.accuracy
    at_risk_df = insights[insights["stock"] < insights["fc_next"].round()]
    k = st.columns(4)
    info_card(k[0], "Expected units next week", f"{insights['fc_next'].sum():,.0f}",
              f"{week_label(current_week + 1)}")
    exp_rev = (insights["fc_next"] * insights.merge(products[["sku", "price"]], on="sku")["price"]).sum()
    info_card(k[1], "Expected revenue next week", f"€{exp_rev:,.0f}", "If everything is in stock")
    info_card(k[2], "Likely to run out", f"{len(at_risk_df)}", "Stock below next week's forecast")
    better = acc["improvement_pct"]
    info_card(k[3], "Forecast accuracy",
              f"{abs(better):.0f}% {'better' if better >= 0 else 'worse'}",
              f"than a simple 4-week average (tested on the last {acc['weeks_tested']} weeks)")

    with st.expander("How the AI forecast works"):
        st.markdown(
            f"""
- **What it learns from:** one year of weekly demand per product (units sold plus missed sales
  that staff log when a customer asks for something that's out of stock).
- **Seasonality:** sales are adjusted for the shop calendar (busy run-up to Christmas, quiet
  January, small summer lift) so the model sees each product's underlying level.
- **Model:** a gradient-boosted machine learning model trained across all {len(products)} products.
  It uses recent sales, longer averages, how much sales jump around, category and price.
- **Range:** two extra models predict a low and a high estimate, so you see a likely range
  (8 weeks out of 10 should fall inside it).
- **AI target:** set at the top of next week's range, so the shelf covers a busy week.
- **Accuracy check:** the model was tested on the last {acc['weeks_tested']} weeks it had not seen.
  Its average error was {acc['mae_model']:.2f} units per product per week, versus
  {acc['mae_naive']:.2f} for a simple 4-week average.
"""
        )

    st.subheader("Forecast for one product")
    cat = choose("Category", ["All"] + sorted(insights["category"].unique()), key="fc_cat")
    pool = insights if cat == "All" else insights[insights["category"] == cat]
    name = st.selectbox("Search or choose a product", pool["name"].tolist(), key="fc_prod")
    row = insights[insights["name"] == name].iloc[0]
    h = history[(history["sku"] == row["sku"]) & (history["week"] > current_week - 26)]
    p = fc.path[fc.path["sku"] == row["sku"]]
    x_hist = [week_start(w) for w in h["week"]]
    x_fc = [week_start(w) for w in p["week"]]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_fc + x_fc[::-1], y=list(p["high"]) + list(p["low"])[::-1],
                             fill="toself", fillcolor="rgba(46,125,107,0.15)", line=dict(width=0), mode="lines",
                             name="Likely range", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=x_hist, y=h["sold"] + h["lost"], mode="lines+markers",
                             name="Actual demand", line=dict(color=GREY)))
    fig.add_trace(go.Scatter(x=x_fc, y=p["forecast"], mode="lines+markers", name="AI forecast",
                             line=dict(color=GREEN, width=3, dash="dash")))
    fig.update_layout(title="Last 26 weeks and next 4 weeks", yaxis_title="Units per week",
                      xaxis_title="Week starting", legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**Next week:** about **{row['fc_next']:.0f}** (likely {row['fc_low']:.0f}–"
                f"{row['fc_high']:.0f}) · **Next 4 weeks:** about {row['fc_4w']:.0f} · "
                f"**In stock:** {int(row['stock'])} · **AI target:** {int(row['ai_target'])} "
                f"(current target {int(row['target'])})")

    st.subheader("All products")
    show = choose("Show", ["All products", "Likely to run out"], key="fc_show")
    tbl = insights.copy()
    tbl["fc_range"] = [f"{lo:.0f}–{hi:.0f}" for lo, hi in zip(tbl["fc_low"], tbl["fc_high"])]
    tbl["risk"] = np.select(
        [tbl["stock"] < tbl["fc_next"].round(), tbl["stock"] < tbl["fc_high"].round()],
        ["🔴 Likely to run out", "🟠 Could run short"], "🟢 Covered")
    tbl["fc_next"] = tbl["fc_next"].round(1)
    tbl["fc_4w"] = tbl["fc_4w"].round(0)
    if show == "Likely to run out":
        tbl = tbl[tbl["risk"].str.contains("run out")]
    tbl = filter_bar(tbl.sort_values("fc_next", ascending=False), "fc_tbl")
    show_table(tbl, ["risk", "name", "stock", "fc_next", "fc_range", "fc_4w", "target",
                     "suggested_target"])
    if st.button("Apply AI targets to all products", type="primary"):
        p2 = st.session_state.products.set_index("sku")
        p2.loc[insights["sku"], "target"] = insights["ai_target"].to_numpy()
        st.session_state.products = p2.reset_index()
        st.success("All targets updated from the AI forecast. Check the Weekly order page.")
        st.rerun()


# ----------------------------------------------------------- weekly order

elif page == "🧾 Weekly order":
    st.header("Weekly order")
    st.caption(f"{week_label(current_week)} · Order quantity = target − current stock, "
               "grouped by supplier.")
    if orders.empty:
        st.success("Nothing to order this week. Every product is at or above its target.")
    else:
        k = st.columns(3)
        info_card(k[0], "Products to order", f"{len(orders)}")
        info_card(k[1], "Total units", f"{int(orders['order_qty'].sum())}")
        info_card(k[2], "Order value (cost)", f"€{orders['line_cost'].sum():,.2f}")

        for supplier, lines in orders.groupby("supplier"):
            with st.expander(f"**{supplier}** · {int(lines['order_qty'].sum())} units · "
                             f"€{lines['line_cost'].sum():,.2f}", expanded=True):
                show_table(lines, ["name", "stock", "target", "order_qty", "unit_cost", "line_cost"])
                msg = order_message(supplier, lines)
                st.code(msg, language=None)
                b1, b2 = st.columns(2)
                b1.link_button("Send via WhatsApp", f"https://wa.me/?text={quote(msg)}",
                               width="stretch")
                email = SUPPLIERS.get(supplier, "")
                b2.link_button("Send via email",
                               f"mailto:{email}?subject={quote('Stock order')}&body={quote(msg)}",
                               width="stretch")

        st.download_button("Download order as CSV", orders.to_csv(index=False),
                           file_name=f"order_{week_start(current_week):%Y-%m-%d}.csv",
                           mime="text/csv")
        if st.session_state.auto_mode or st.session_state.ai_autopilot:
            st.info("Automatic ordering is on: this order is approved when the next week runs.")
        elif st.session_state.approved is not None:
            st.success("Order approved. It will arrive before next week opens.")
        elif st.button("✅ Approve order", type="primary"):
            approved = pd.Series(0, index=products["sku"])
            approved.loc[orders["sku"]] = orders["order_qty"].to_numpy()
            st.session_state.approved = approved.to_numpy()
            st.rerun()
        else:
            st.caption("If the order isn't approved, nothing gets delivered next week.")


# ------------------------------------------------------------- stock count

elif page == "✏️ Stock count":
    st.header("Stock count")
    st.caption(f"{week_label(current_week)} · Count what's on the shelf by typing or scanning. "
               "Without EPOS data, sold = opening stock − count.")
    latest = history[history["week"] == current_week].merge(
        insights[["sku", "name", "category", "barcode"]], on="sku")
    mode = choose("How do you want to count?", ["⌨️ Type counts", "🔫 Scan with barcode scanner"],
                  key="sc_mode")

    if mode.startswith("⌨️"):
        category = choose("Category", ["All"] + sorted(latest["category"].unique()), key="sc_cat")
        view = latest if category == "All" else latest[latest["category"] == category]
        edited = st.data_editor(
            view[["sku", "name", "opening", "closing"]].rename(
                columns={"closing": "count", "name": "Product", "opening": "Opening stock"}),
            disabled=["sku", "Product", "Opening stock"], hide_index=True, width="stretch",
            column_config={"sku": None,
                           "count": st.column_config.NumberColumn("Count on shelf", min_value=0,
                                                                  step=1)},
        )
        if st.button("Save count", type="primary"):
            apply_counts(dict(zip(edited["sku"], edited["count"])))
            st.success("Count saved. Sales, alerts and the order list have been updated.")
            st.rerun()
    else:
        def on_scan():
            code = st.session_state.scan_box
            st.session_state.scan_box = ""
            if not code.strip():
                return
            prod = find_by_code(code)
            if prod is None:
                st.session_state.last_scan = ("error", f"Barcode {code.strip()} not found. "
                                              "Add it on the Products page.")
                return
            n = st.session_state.scan_counts.get(prod["sku"], 0) + 1
            st.session_state.scan_counts[prod["sku"]] = n
            st.session_state.last_scan = (
                "ok", f"{prod['brand']} {prod['product']} {prod['variant']} · counted {n}")

        st.info("Click in the box below, then scan each item on the shelf. A USB barcode "
                "scanner types the code and presses Enter for you. Each scan adds 1. "
                "You can also type a barcode and press Enter.")
        st.text_input("Scan here", key="scan_box", on_change=on_scan,
                      placeholder="Waiting for scan…")
        if st.session_state.last_scan:
            kind, msg = st.session_state.last_scan
            (st.success if kind == "ok" else st.error)(msg)

        sc = st.session_state.scan_counts
        if sc:
            scanned = latest[latest["sku"].isin(sc)].assign(
                scanned=lambda d: d["sku"].map(sc)).sort_values("name")
            st.dataframe(scanned[["name", "barcode", "opening", "scanned"]].rename(
                columns={"name": "Product", "barcode": "Barcode", "opening": "Opening stock",
                         "scanned": "Scanned"}), hide_index=True, width="stretch")
            zero_cat = choose("Products in this category that weren't scanned are…",
                              ["Not counted (leave as is)"] + [f"0 in {c}" for c in
                                                               sorted(latest["category"].unique())],
                              key="sc_zero")
            c1, c2 = st.columns(2)
            if c1.button("✅ Save scanned counts", type="primary", width="stretch"):
                counts = dict(sc)
                if zero_cat.startswith("0 in "):
                    cat = zero_cat[5:]
                    for sku in latest.loc[latest["category"] == cat, "sku"]:
                        counts.setdefault(sku, 0)
                apply_counts(counts)
                st.session_state.scan_counts = {}
                st.session_state.last_scan = None
                st.success(f"Saved counts for {len(counts)} products.")
                st.rerun()
            if c2.button("Clear scans", width="stretch"):
                st.session_state.scan_counts = {}
                st.session_state.last_scan = None
                st.rerun()
        with st.expander("No scanner? Demo barcodes to try"):
            st.dataframe(latest[["name", "barcode"]].head(10).rename(
                columns={"name": "Product", "barcode": "Barcode"}), hide_index=True)

    st.subheader("Shrinkage check")
    st.caption("When EPOS sales are imported and you then count the shelf, Stockvane compares "
               "expected stock with what's actually there. The gap is shrinkage: theft, damage "
               "or mistakes.")
    sh = latest.merge(products[["sku", "unit_cost"]], on="sku")
    sh = sh[sh["shrink"] > 0].copy()
    if sh.empty:
        st.success("No shrinkage recorded this week. (Import EPOS sales, then count, to check.)")
    else:
        sh["expected"] = sh["closing"] + sh["shrink"]
        sh["value"] = (sh["shrink"] * sh["unit_cost"]).round(2)
        k = st.columns(2)
        info_card(k[0], "Units missing", f"{int(sh['shrink'].sum())}")
        info_card(k[1], "Value missing (cost)", f"€{sh['value'].sum():,.2f}")
        st.dataframe(sh[["name", "expected", "closing", "shrink", "value"]].rename(
            columns={"name": "Product", "expected": "Expected", "closing": "Counted",
                     "shrink": "Missing", "value": "Value (€)"}), hide_index=True, width="stretch")


# ------------------------------------------------------------- import data

elif page == "📥 Import data":
    st.header("Import data")
    st.caption("Load sales and products from an EPOS system or spreadsheet instead of typing them.")
    tab_sales, tab_products = st.tabs(["🧾 EPOS sales report", "📦 Product list"])

    with tab_sales:
        st.markdown(
            "Export a **sales report** from your EPOS (most have an *Export to CSV/Excel* button) and "
            "upload it here. Stockvane matches each line to a product by **barcode, code or name** "
            "and records what sold this week, so you don't need to count to know sales.")
        this_wk = history[history["week"] == current_week].merge(
            products[["sku", "barcode", "brand", "product", "variant"]], on="sku")
        sample = this_wk[this_wk["sold"] > 0].assign(
            Date=f"{week_start(current_week):%Y-%m-%d}",
            Product=lambda d: d["brand"] + " " + d["product"] + " " + d["variant"])
        sample = sample[["Date", "barcode", "Product", "sold"]].rename(
            columns={"barcode": "Barcode", "sold": "Qty"})
        st.download_button("⬇️ Download a sample EPOS sales report (this week)",
                           sample.to_csv(index=False), "sample_epos_sales.csv", "text/csv")
        up = st.file_uploader("Upload sales report (CSV or Excel)", type=["csv", "xlsx"],
                              key="sales_file")
        if up is not None:
            try:
                raw = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
                sales, unmatched = parse_sales(raw, products)
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't read that file: {e}")
            else:
                k = st.columns(3)
                info_card(k[0], "Lines in file", f"{len(raw)}")
                info_card(k[1], "Products matched", f"{len(sales)}")
                info_card(k[2], "Units sold", f"{int(sales['qty'].sum())}")
                if len(unmatched):
                    st.warning(f"{len(unmatched)} lines didn't match a product. Add them on the "
                               "Products page or check the names.")
                    st.dataframe(unmatched, hide_index=True)
                zero_rest = st.checkbox("Products not in the report sold nothing this week",
                                        value=True)
                if st.button("✅ Apply sales to this week", type="primary"):
                    h = st.session_state.history
                    wk = h["week"] == current_week
                    qty = dict(zip(sales["sku"], sales["qty"]))
                    for idx in h.index[wk]:
                        sku = h.at[idx, "sku"]
                        if sku in qty or zero_rest:
                            q = int(qty.get(sku, 0))
                            sold = min(q, int(h.at[idx, "opening"]))
                            h.at[idx, "epos_sold"] = q
                            h.at[idx, "sold"] = sold
                            h.at[idx, "closing"] = int(h.at[idx, "opening"]) - sold
                            h.at[idx, "shrink"] = 0
                    st.session_state.history = h
                    st.session_state.flash = ("Sales applied. Stock, alerts, forecasts and the order "
                                              "list are updated. Count the shelf to check shrinkage.")
                    st.rerun()

    with tab_products:
        st.markdown(
            "Setting up a new shop? Export the **product list** from your EPOS or supplier and "
            "upload it. Existing products (same barcode or name) are updated; new ones are added. "
            "Columns can include Barcode, Brand, Product, Variant, Category, Supplier, Price, "
            "Cost and Target.")
        st.download_button("⬇️ Download product list template", PRODUCTS_TEMPLATE.to_csv(index=False),
                           "product_template.csv", "text/csv")
        up = st.file_uploader("Upload product list (CSV or Excel)", type=["csv", "xlsx"],
                              key="prod_file")
        if up is not None:
            try:
                raw = pd.read_csv(up) if up.name.endswith(".csv") else pd.read_excel(up)
                updates, new = parse_products(raw, products)
            except Exception as e:  # noqa: BLE001
                st.error(f"Couldn't read that file: {e}")
            else:
                k = st.columns(2)
                info_card(k[0], "Existing products to update", f"{len(updates)}")
                info_card(k[1], "New products to add", f"{len(new)}")
                if len(new):
                    st.dataframe(new, hide_index=True, width="stretch")
                if st.button("✅ Import products", type="primary"):
                    if len(updates):
                        update_products(updates)
                    added = add_products(new) if len(new) else 0
                    st.success(f"Updated {len(updates)} and added {added} products.")
                    st.rerun()


# ---------------------------------------------------------------- products

elif page == "🗂️ Products":
    st.header("Products & categories")
    st.caption("Add, edit or remove products. Changes apply everywhere in the app.")
    cats = sorted(set(st.session_state.categories) | set(products["category"]))

    with st.expander("🏷️ Manage categories", expanded=False):
        counts = products["category"].value_counts()
        st.dataframe(pd.DataFrame({"Category": cats,
                                   "Products": [int(counts.get(c, 0)) for c in cats]}),
                     hide_index=True)
        c1, c2 = st.columns([3, 1])
        new_cat = c1.text_input("New category name", placeholder="e.g. Accessories",
                                key="new_cat")
        c2.write("")
        if c2.button("Add category", width="stretch") and new_cat.strip():
            if new_cat.strip() not in st.session_state.categories:
                st.session_state.categories.append(new_cat.strip())
            st.rerun()
        empty = [c for c in cats if counts.get(c, 0) == 0]
        if empty:
            gone = choose("Remove an empty category", ["—"] + empty, key="del_cat")
            if gone != "—" and st.button(f"Remove {gone}"):
                st.session_state.categories.remove(gone)
                st.rerun()

    cat = choose("Show category", ["All"] + cats, key="pm_cat")
    view = products if cat == "All" else products[products["category"] == cat]
    suppliers = sorted(set(SUPPLIERS) | set(products["supplier"]) | {"Unassigned"})
    cols = ["sku", "barcode", "category", "brand", "product", "variant", "supplier",
            "unit_cost", "price", "target"]
    edited = st.data_editor(
        view[cols], num_rows="dynamic", hide_index=True, width="stretch", key=f"prod_editor_{cat}",
        column_config={
            "sku": st.column_config.TextColumn("Code", disabled=True,
                                               help="Created automatically for new products"),
            "barcode": st.column_config.TextColumn("Barcode",
                                                   help="Leave empty to create an in-store barcode"),
            "category": st.column_config.SelectboxColumn("Category", options=cats, required=True),
            "brand": st.column_config.TextColumn("Brand"),
            "product": st.column_config.TextColumn("Product", required=True),
            "variant": st.column_config.TextColumn("Variant"),
            "supplier": st.column_config.SelectboxColumn("Supplier", options=suppliers),
            "unit_cost": st.column_config.NumberColumn("Cost (€)", min_value=0.0, format="%.2f"),
            "price": st.column_config.NumberColumn("Price (€)", min_value=0.0, format="%.2f"),
            "target": st.column_config.NumberColumn("Target", min_value=0, step=1),
        },
    )
    st.caption("➕ Add a row at the bottom of the table for a new product. To delete, tick the "
               "row's checkbox on the left and press the bin icon. Then save.")
    if st.button("💾 Save product changes", type="primary"):
        before = set(view["sku"])
        kept = edited.dropna(subset=["sku"])
        removed = before - set(kept["sku"])
        fresh = edited[edited["sku"].isna() & edited["product"].notna()]
        if removed:
            remove_products(list(removed))
        update_products(kept)
        added = add_products(fresh.drop(columns="sku")) if len(fresh) else 0
        st.success(f"Saved. {len(kept)} updated, {added} added, {len(removed)} removed.")
        st.rerun()


# ----------------------------------------------------------- smart targets

elif page == "🎯 Smart targets":
    st.header("Smart targets")
    st.caption("The AI target is the top of next week's forecast range, so the shelf covers a "
               "busy week without overstocking. Tick the ones you want and apply.")
    changes = insights[insights["suggested_target"] != insights["target"]].copy()
    if changes.empty:
        st.success("All targets match the AI suggestions.")
    else:
        changes["accept"] = True
        changes["change"] = np.where(changes["suggested_target"] > changes["target"],
                                     "↑ Raise", "↓ Lower")
        edited = st.data_editor(
            changes[["accept", "name", "speed", "avg_per_week", "target", "suggested_target",
                     "change", "reason"]].rename(columns=LABELS),
            disabled=[LABELS[c] for c in ["name", "speed", "avg_per_week", "target",
                                          "suggested_target", "reason"]] + ["change"],
            hide_index=True, width="stretch",
            column_config={"accept": st.column_config.CheckboxColumn("Accept"),
                           "change": st.column_config.TextColumn("Change")},
        )
        if st.button("Apply selected targets", type="primary"):
            chosen = changes.loc[edited["accept"].to_numpy(), ["sku", "suggested_target"]]
            p = st.session_state.products.set_index("sku")
            p.loc[chosen["sku"], "target"] = chosen["suggested_target"].to_numpy()
            st.session_state.products = p.reset_index()
            st.success(f"Updated {len(chosen)} targets. Check the Weekly order page.")
            st.rerun()

    with st.expander("Edit targets manually"):
        manual = st.data_editor(
            products[["sku", "brand", "product", "variant", "target"]].rename(
                columns={"brand": "Brand", "product": "Product", "variant": "Variant"}),
            disabled=["sku", "Brand", "Product", "Variant"], hide_index=True, width="stretch",
            column_config={"sku": None,
                           "target": st.column_config.NumberColumn("Target", min_value=0, step=1)},
            key="manual_targets",
        )
        if st.button("Save manual targets"):
            st.session_state.products["target"] = manual["target"].astype(int).to_numpy()
            st.rerun()


# -------------------------------------------------------- product insights

elif page == "🔍 Product insights":
    st.header("Product insights")
    st.caption("Pick a product to see how it sells.")
    cat = choose("Category", ["All"] + sorted(insights["category"].unique()), key="pi_cat")
    pool = insights if cat == "All" else insights[insights["category"] == cat]
    brands = sorted(products.loc[products["sku"].isin(pool["sku"]), "brand"].unique())
    brand = choose("Brand", ["All"] + brands, key=f"pi_brand_{cat}")
    if brand != "All":
        pool = pool[pool["sku"].isin(products.loc[products["brand"] == brand, "sku"])]
    name = st.selectbox("Search or choose a product", pool["name"].tolist(), key="pi_prod")
    row = insights[insights["name"] == name].iloc[0]

    k = st.columns(5)
    info_card(k[0], "In stock", f"{int(row['stock'])}", f"Target {int(row['target'])}")
    info_card(k[1], "Sold last week", f"{int(row['sold_1w'])}")
    info_card(k[2], "Sold last 2 weeks", f"{int(row['sold_2w'])}")
    info_card(k[3], "Sold last 4 weeks", f"{int(row['sold_4w'])}")
    info_card(k[4], "AI forecast next week", f"{row['fc_next']:.0f}",
              f"Likely {row['fc_low']:.0f}–{row['fc_high']:.0f}")
    st.markdown(f"**Speed:** {row['speed']} · **Trend:** {row['trend']} · "
                f"**Status:** {STATUS_ICON[row['status']]} {row['status']} · "
                f"**AI target:** {int(row['suggested_target'])}")

    period = choose("Show sales by", ["Week", "2 weeks", "Month (4 weeks)"], key="pi_period")
    size = {"Week": 1, "2 weeks": 2, "Month (4 weeks)": 4}[period]
    h = history[(history["sku"] == row["sku"]) & (history["week"] > current_week - 26)].copy()
    h["period"] = (h["week"] - h["week"].min()) // size
    g = h.groupby("period").agg(Sold=("sold", "sum"), Missed=("lost", "sum"),
                                Stock=("closing", "last"), Target=("target", "last"),
                                first=("week", "min")).reset_index()
    g["Period"] = [f"{week_start(w):%d %b}" for w in g["first"]]
    g = g.rename(columns={"Missed": "Missed sales"})
    unit = {1: "week", 2: "2 weeks", 4: "month"}[size]
    fig = px.bar(g, x="Period", y=["Sold", "Missed sales"], barmode="stack",
                 title=f"Sales per {unit} (last 26 weeks)",
                 labels={"value": "Units", "variable": "", "Period": "Starting"},
                 color_discrete_map={"Sold": GREEN, "Missed sales": AMBER})
    fig.update_xaxes(type="category")
    st.plotly_chart(fig, width="stretch")
    fig = px.line(g, x="Period", y=["Stock", "Target"], markers=True,
                  title=f"Stock on shelf (end of each {unit}) vs target",
                  labels={"value": "Units", "variable": "", "Period": "Starting"},
                  color_discrete_map={"Stock": GREEN, "Target": GREY})
    fig.update_xaxes(type="category")
    st.plotly_chart(fig, width="stretch")

    st.subheader("All products")
    df = filter_bar(insights, "ins_all")
    show_table(status_table(df), ["status", "name", "stock", "sold_1w", "sold_2w", "sold_4w",
                                  "avg_per_week", "trend", "speed"])


# --------------------------------------------------------------- overstock

elif page == "📦 Overstock":
    st.header("Overstock & dead stock")
    st.caption("Products with more than 8 weeks of stock on the shelf. These take space "
               "from faster sellers and tie up cash.")
    over = insights[insights["status"] == "Overstock"].copy()
    if over.empty:
        st.success("No overstocked products.")
    else:
        over["weeks_cover"] = over["weeks_cover"].fillna(float("inf"))
        over["excess_units"] = (over["stock"] - over["suggested_target"]).clip(lower=0)
        k = st.columns(3)
        info_card(k[0], "Overstocked products", f"{len(over)}")
        info_card(k[1], "Excess units", f"{int(over['excess_units'].sum())}")
        info_card(k[2], "Cash tied up (cost)", f"€{over['stock_value'].sum():,.2f}")
        over = over.sort_values("weeks_cover", ascending=False)
        over["weeks_cover"] = over["weeks_cover"].map(
            lambda w: "No recent sales" if w == float("inf") else f"{w:.0f}")
        over = filter_bar(over, "over")
        show_table(over, ["name", "stock", "avg_per_week", "weeks_cover", "excess_units", "stock_value"])
        st.markdown("**Ideas:** stop reordering these, ask the supplier about returns or swaps, "
                    "run a bundle or discount, and move them off prime shelf space.")


# ----------------------------------------------------- manual vs stockvane

elif page == "⚖️ Manual vs Stockvane":
    st.header("Manual rule vs Stockvane")
    st.caption(
        "A what-if test. Both methods face exactly the same simulated customers and start from the "
        "same stock. Manual = keep 3 of everything. Stockvane = targets recalculated every week "
        "from recent sales, starting after 4 weeks."
    )
    weeks = st.slider("Weeks to compare", 8, HISTORY_WEEKS + FUTURE_WEEKS, HISTORY_WEEKS)
    base, demand, start = st.session_state.base
    table = compare_policies(base, demand, start, weeks)
    shown = table.copy()
    for col in shown.columns[:2]:
        shown[col] = shown[col].map(fmt_number)
    st.dataframe(shown, width="stretch")

    man = simulate(base, demand, start, "manual", weeks).groupby("week")["lost"].sum()
    smt = simulate(base, demand, start, "smart", weeks).groupby("week")["lost"].sum()
    chart = pd.DataFrame({"Week": [week_start(w) for w in man.index],
                          "Manual": man.values, "Stockvane": smt.values})
    fig = px.line(chart, x="Week", y=["Manual", "Stockvane"], markers=True,
                  title="Missed sales per week (units)",
                  labels={"value": "Units", "variable": "", "Week": "Week starting"},
                  color_discrete_map={"Manual": AMBER, "Stockvane": GREEN})
    st.plotly_chart(fig, width="stretch")
    st.info("Stockvane keeps more of the fast sellers on the shelf, so stock value goes up, "
            "but far fewer customers leave without what they came for. Results come from "
            "simulated data.")


# ------------------------------------------------------------------- about

else:
    st.header("About Stockvane")
    st.markdown(
        """
**The problem.** In many small retail shops, stock checks are done by hand: walking the
shelves, writing counts in a phone, and guessing what to order. Fast sellers run out, while
boxes of slow flavours take up space.

**What Stockvane does**
- Weekly stock count → sales calculated automatically (last count + deliveries − this count)
- Clickable dashboard with out-of-stock, low-stock, sales and stock value lists
- Sales history for up to 12 months: weekly, fortnightly, monthly, half-yearly, yearly
- AI demand forecasting (machine learning) for the next 4 weeks, with a likely range
- AI targets and an AI autopilot that updates targets and places orders each week
- Weekly order list grouped by supplier, ready for WhatsApp or email
- Overstock and dead stock report

**Inventory methods used:** periodic review, order-up-to level, safety stock, sales velocity,
weeks of cover, gradient-boosted demand forecasting with quantile ranges.

**Data.** The product range reflects a specialist vape retailer in Ireland. Suppliers, costs,
stock levels and sales are fictional and simulated.

Built by Muhammad Abu Bakar · MSc Procurement and Supply Chain, Griffith College Dublin.
        """
    )
