"""Stockvane: retail inventory and reorder optimisation (Streamlit app).

Run locally:  streamlit run app.py
"""

from __future__ import annotations

from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from stockvane.data import (FUTURE_WEEKS, HISTORY_WEEKS, initial_stock,
                            load_products, simulate_demand)
from stockvane.engine import (compare_policies, fmt_number, order_list, order_message,
                              order_up_to, product_insights, run_week, simulate)

st.set_page_config(page_title="Stockvane", page_icon="📦", layout="wide")

STATUS_ICON = {"Out of stock": "🔴", "Low": "🟠", "Overstock": "🟣", "OK": "🟢"}


# ------------------------------------------------------------------ state

def reset_demo() -> None:
    products = load_products()
    demand = simulate_demand(products, HISTORY_WEEKS + FUTURE_WEEKS)
    start = initial_stock(products)
    st.session_state.products = products
    st.session_state.demand = demand
    st.session_state.start_stock = start
    # The first 12 weeks are run the "manual" way: keep about 3 of everything.
    st.session_state.history = simulate(products, demand, start, "manual", HISTORY_WEEKS)
    st.session_state.approved = None   # order approved for delivery next week
    st.session_state.auto_mode = False


if "history" not in st.session_state:
    reset_demo()

products: pd.DataFrame = st.session_state.products
history: pd.DataFrame = st.session_state.history
current_week = int(history["week"].max())
insights = product_insights(history, products)
orders = order_list(insights, products)


def week_label(w: int) -> str:
    return f"Week {w + 1}"


def simulate_next_week() -> None:
    """Deliver the approved order, then run a week of (simulated) customer demand."""
    hist = st.session_state.history
    w = int(hist["week"].max()) + 1
    if w >= st.session_state.demand.shape[0]:
        st.toast("End of the simulated period. Reset the demo to start again.")
        return
    prods = st.session_state.products
    last = hist[hist["week"] == w - 1].set_index("sku").loc[prods["sku"]]
    closing_prev = last["closing"].to_numpy()

    if st.session_state.auto_mode:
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
    })
    st.session_state.history = pd.concat([hist, new_rows], ignore_index=True)
    st.session_state.approved = None


# ---------------------------------------------------------------- sidebar

with st.sidebar:
    st.title("📦 Stockvane")
    st.caption("Retail inventory & reorder optimisation")
    page = st.radio("Go to", [
        "Dashboard", "Weekly order", "Stock count", "Smart targets",
        "Product insights", "Overstock", "Manual vs Stockvane", "About",
    ], label_visibility="collapsed")

    st.divider()
    st.markdown(f"**Current:** {week_label(current_week)}")
    st.session_state.auto_mode = st.toggle(
        "Auto mode", value=st.session_state.auto_mode,
        help="Each week, the suggested order is approved and delivered automatically.")
    if st.button("▶ Simulate next week", use_container_width=True, type="primary"):
        simulate_next_week()
        st.rerun()
    if st.button("↺ Reset demo", use_container_width=True):
        reset_demo()
        st.rerun()
    st.caption("Demo: real product range; suppliers, costs, stock and sales are simulated.")


def status_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["status"] = df["status"].map(lambda s: f"{STATUS_ICON[s]} {s}")
    return df


# -------------------------------------------------------------- dashboard

if page == "Dashboard":
    st.header(f"Dashboard · {week_label(current_week)}")
    this_week = history[history["week"] == current_week].merge(products[["sku", "price"]], on="sku")
    prev_week = history[history["week"] == current_week - 1]

    c = st.columns(5)
    c[0].metric("Products", len(products))
    c[1].metric("Out of stock", int((insights["status"] == "Out of stock").sum()))
    c[2].metric("Low stock", int((insights["status"] == "Low").sum()))
    c[3].metric("Units sold this week", int(this_week["sold"].sum()),
                delta=int(this_week["sold"].sum() - prev_week["sold"].sum()))
    c[4].metric("Stock value (cost)", f"€{insights['stock_value'].sum():,.0f}")

    lost = int(this_week["lost"].sum())
    if lost:
        st.warning(f"About {lost} sales were missed this week because products were out of stock "
                   f"(≈ €{(this_week['lost'] * this_week['price']).sum():,.0f}).")

    left, right = st.columns([3, 2])
    with left:
        weekly = history.groupby("week", as_index=False)[["sold", "lost"]].sum()
        weekly["Week"] = weekly["week"] + 1
        fig = px.bar(weekly, x="Week", y=["sold", "lost"], barmode="stack",
                     labels={"value": "Units", "variable": ""},
                     title="Units sold vs missed sales per week",
                     color_discrete_map={"sold": "#2e7d6b", "lost": "#e0a040"})
        st.plotly_chart(fig, use_container_width=True)
    with right:
        top = insights.nlargest(10, "sold_4w")[["name", "sold_4w"]]
        fig = px.bar(top.sort_values("sold_4w"), x="sold_4w", y="name", orientation="h",
                     title="Best sellers (last 4 weeks)", labels={"sold_4w": "Units", "name": ""},
                     color_discrete_sequence=["#2e7d6b"])
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Needs attention")
    attention = insights[insights["status"] != "OK"].sort_values(["status", "name"])
    st.dataframe(status_table(attention)[["status", "name", "stock", "target", "avg_per_week", "weeks_cover"]],
                 hide_index=True, use_container_width=True)


# ----------------------------------------------------------- weekly order

elif page == "Weekly order":
    st.header(f"Weekly order · end of {week_label(current_week)}")
    st.caption("Order quantity = target − current stock, grouped by supplier.")
    if orders.empty:
        st.success("Nothing to order this week. Every product is at or above its target.")
    else:
        c = st.columns(3)
        c[0].metric("Products to order", len(orders))
        c[1].metric("Total units", int(orders["order_qty"].sum()))
        c[2].metric("Order value (cost)", f"€{orders['line_cost'].sum():,.2f}")

        from stockvane.data import SUPPLIERS
        for supplier, lines in orders.groupby("supplier"):
            with st.expander(f"**{supplier}** · {int(lines['order_qty'].sum())} units · "
                             f"€{lines['line_cost'].sum():,.2f}", expanded=True):
                st.dataframe(lines.drop(columns="supplier"), hide_index=True, use_container_width=True)
                msg = order_message(supplier, lines)
                st.code(msg, language=None)
                b1, b2 = st.columns(2)
                b1.link_button("Send via WhatsApp", f"https://wa.me/?text={quote(msg)}",
                               use_container_width=True)
                email = SUPPLIERS.get(supplier, "")
                b2.link_button("Send via email",
                               f"mailto:{email}?subject={quote('Stock order')}&body={quote(msg)}",
                               use_container_width=True)

        st.download_button("Download order as CSV", orders.to_csv(index=False),
                           file_name=f"order_week_{current_week + 1}.csv", mime="text/csv")

        if st.session_state.auto_mode:
            st.info("Auto mode is on: this order is approved automatically when the next week runs.")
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

elif page == "Stock count":
    st.header(f"Stock count · {week_label(current_week)}")
    st.caption("Type what's actually on the shelf. Sold = opening stock (last count + deliveries) − this count.")
    latest = history[history["week"] == current_week].merge(
        insights[["sku", "name", "category"]], on="sku")
    category = st.selectbox("Category", ["All"] + sorted(latest["category"].unique()))
    view = latest if category == "All" else latest[latest["category"] == category]
    edited = st.data_editor(
        view[["sku", "name", "opening", "closing"]].rename(columns={"closing": "count"}),
        disabled=["sku", "name", "opening"], hide_index=True, use_container_width=True,
        column_config={"count": st.column_config.NumberColumn("Count on shelf", min_value=0, step=1)},
    )
    if st.button("Save count", type="primary"):
        h = st.session_state.history
        for _, r in edited.iterrows():
            mask = (h["week"] == current_week) & (h["sku"] == r["sku"])
            opening = int(h.loc[mask, "opening"].iloc[0])
            count = int(r["count"])
            h.loc[mask, "closing"] = count
            h.loc[mask, "sold"] = max(0, opening - count)
        st.session_state.history = h
        st.success("Count saved. Sales, alerts and the order list have been updated.")
        st.rerun()


# ----------------------------------------------------------- smart targets

elif page == "Smart targets":
    st.header("Smart targets")
    st.markdown(
        "Suggested target = average weekly sales (last 4 weeks) + a safety buffer for weeks that "
        "sell more than usual. If a product ran out, sales were capped by the empty shelf, so the "
        "target is raised further. Slow sellers get lower targets to free up shelf space."
    )
    changes = insights[insights["suggested_target"] != insights["target"]].copy()
    if changes.empty:
        st.success("All targets match the current suggestions.")
    else:
        changes["accept"] = True
        changes["change"] = np.where(changes["suggested_target"] > changes["target"], "↑ raise", "↓ lower")
        edited = st.data_editor(
            changes[["accept", "name", "speed", "avg_per_week", "target", "suggested_target",
                     "change", "reason"]],
            disabled=["name", "speed", "avg_per_week", "target", "suggested_target", "change", "reason"],
            hide_index=True, use_container_width=True,
            column_config={"accept": st.column_config.CheckboxColumn("Accept"),
                           "suggested_target": st.column_config.NumberColumn("Suggested")},
        )
        if st.button("Apply selected targets", type="primary"):
            chosen = changes.loc[edited["accept"].to_numpy(), ["sku", "suggested_target"]]
            p = st.session_state.products.set_index("sku")
            p.loc[chosen["sku"], "target"] = chosen["suggested_target"].to_numpy()
            st.session_state.products = p.reset_index()
            st.success(f"Updated {len(chosen)} targets. Check the Weekly order page.")
            st.rerun()

    st.subheader("Edit targets manually")
    manual = st.data_editor(
        products[["sku", "brand", "product", "variant", "target"]],
        disabled=["sku", "brand", "product", "variant"], hide_index=True, use_container_width=True,
        column_config={"target": st.column_config.NumberColumn("Target", min_value=0, step=1)},
        key="manual_targets",
    )
    if st.button("Save manual targets"):
        st.session_state.products["target"] = manual["target"].astype(int).to_numpy()
        st.rerun()


# -------------------------------------------------------- product insights

elif page == "Product insights":
    st.header("Product insights")
    name = st.selectbox("Product", insights["name"].tolist())
    row = insights[insights["name"] == name].iloc[0]
    c = st.columns(5)
    c[0].metric("In stock", int(row["stock"]), help=f"Target {int(row['target'])}")
    c[1].metric("Sold last week", int(row["sold_1w"]))
    c[2].metric("Last 2 weeks (≈15 days)", int(row["sold_2w"]))
    c[3].metric("Last 4 weeks (≈month)", int(row["sold_4w"]))
    c[4].metric("Avg per week", row["avg_per_week"], help=row["trend"])
    st.markdown(f"**Speed:** {row['speed']} · **Trend:** {row['trend']} · "
                f"**Status:** {STATUS_ICON[row['status']]} {row['status']} · "
                f"**Suggested target:** {int(row['suggested_target'])} ({row['reason']})")

    h = history[history["sku"] == row["sku"]].copy()
    h["Week"] = h["week"] + 1
    fig = px.bar(h, x="Week", y=["sold", "lost"], barmode="stack", title="Weekly sales",
                 labels={"value": "Units", "variable": ""},
                 color_discrete_map={"sold": "#2e7d6b", "lost": "#e0a040"})
    st.plotly_chart(fig, use_container_width=True)
    fig = px.line(h, x="Week", y=["closing", "target"], markers=True,
                  title="Stock on shelf (end of week) vs target",
                  labels={"value": "Units", "variable": ""})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("All products")
    st.dataframe(status_table(insights)[["status", "name", "stock", "sold_1w", "sold_2w", "sold_4w",
                                         "avg_per_week", "trend", "speed"]],
                 hide_index=True, use_container_width=True)


# --------------------------------------------------------------- overstock

elif page == "Overstock":
    st.header("Overstock & dead stock")
    st.caption("Products with more than 8 weeks of stock on the shelf. These take space "
               "from faster sellers and tie up cash.")
    over = insights[insights["status"] == "Overstock"].copy()
    if over.empty:
        st.success("No overstocked products.")
    else:
        over["weeks_cover"] = over["weeks_cover"].fillna(float("inf"))
        over["excess_units"] = over["stock"] - over["suggested_target"]
        c = st.columns(3)
        c[0].metric("Overstocked products", len(over))
        c[1].metric("Excess units", int(over["excess_units"].sum()))
        c[2].metric("Cash tied up (cost)", f"€{over['stock_value'].sum():,.2f}")
        st.dataframe(
            over.sort_values("weeks_cover", ascending=False)[
                ["name", "stock", "avg_per_week", "weeks_cover", "excess_units", "stock_value"]],
            hide_index=True, use_container_width=True,
            column_config={"weeks_cover": st.column_config.NumberColumn("Weeks of cover", format="%.0f")},
        )
        st.markdown("**Ideas:** stop reordering these, ask the supplier about returns or swaps, "
                    "run a bundle or discount, and move them off prime shelf space.")


# ----------------------------------------------------- manual vs stockvane

elif page == "Manual vs Stockvane":
    st.header("Manual rule vs Stockvane")
    weeks = st.slider("Weeks to simulate", 8, HISTORY_WEEKS + FUTURE_WEEKS, HISTORY_WEEKS + FUTURE_WEEKS)
    st.caption(
        "Both methods face exactly the same simulated customer demand and start from the same "
        "stock. Manual = keep 3 of everything. Stockvane = targets recalculated weekly from "
        "recent sales, starting after 4 weeks of history."
    )
    demand = st.session_state.demand
    start = st.session_state.start_stock
    base = load_products()
    table = compare_policies(base, demand, start, weeks)
    shown = table.copy()
    for col in shown.columns[:2]:
        shown[col] = shown[col].map(fmt_number)
    st.dataframe(shown, use_container_width=True)

    man = simulate(base, demand, start, "manual", weeks).groupby("week")["lost"].sum()
    smt = simulate(base, demand, start, "smart", weeks).groupby("week")["lost"].sum()
    chart = pd.DataFrame({"Week": man.index + 1, "Manual": man.values, "Stockvane": smt.values})
    fig = px.line(chart, x="Week", y=["Manual", "Stockvane"], markers=True,
                  title="Missed sales per week (units)", labels={"value": "Units", "variable": ""},
                  color_discrete_map={"Manual": "#e0a040", "Stockvane": "#2e7d6b"})
    st.plotly_chart(fig, use_container_width=True)
    st.info("Stockvane keeps more of the fast sellers on the shelf, so stock value goes up a bit, "
            "but far fewer customers leave without what they came for. Results come from simulated "
            "data and depend on the assumptions in stockvane/data.py.")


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
- Target stock level per product and an order-up-to reorder list, grouped by supplier
- Smart target suggestions from recent sales, with a safety buffer and stockout correction
- Averages for 1 week, 2 weeks and 4 weeks, trends and speed classes
- Overstock and dead stock report
- Auto mode: orders are prepared and approved each week

**Inventory methods used:** periodic review, order-up-to level (min/max), safety stock,
sales velocity, weeks of cover.

**Data.** The product range reflects a specialist vape retailer in Ireland. Suppliers, costs, stock levels and sales are fictional and simulated.

Built by Muhammad Abu Bakar · MSc Procurement and Supply Chain, Griffith College Dublin.
        """
    )
