"""Smoke test: every page renders and the main buttons work."""

from streamlit.testing.v1 import AppTest

PAGES = ["📊 Dashboard", "📈 Sales history", "🔮 AI forecast", "🧾 Purchase orders",
         "🚚 Goods in", "✏️ Stock count", "📥 Import data", "📒 Stock ledger", "🤝 Suppliers",
         "🗂️ Products", "🎯 Smart targets", "🔍 Product insights", "📦 Overstock",
         "⚖️ Manual vs Stockvane", "ℹ️ About"]


def test_all_pages_render():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page


def test_simulate_week_and_apply_targets():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    weeks_before = at.session_state.history["week"].max()
    at.sidebar.radio[0].set_value("🎯 Smart targets").run()
    apply = [b for b in at.button if b.label == "Apply selected targets"][0]
    apply.click().run()
    assert not at.exception
    sim = [b for b in at.sidebar.button if "Simulate" in b.label][0]
    sim.click().run()
    assert at.session_state.history["week"].max() == weeks_before + 1


def test_dashboard_cards_and_period_filters():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    for key in ["cardbtn_All_products", "cardbtn_Sold_this_week", "cardbtn_Stock_value", "cardbtn_Low_stock",
                "cardbtn_risk", "cardbtn_missed"]:
        at.button(key=key).click().run()
        assert not at.exception, key
    at.sidebar.radio[0].set_value("📈 Sales history").run()
    for option in ["Weekly", "Every 2 weeks", "Monthly", "Half-yearly", "Yearly"]:
        at.segmented_control(key="sh_period").set_value(option).run()
        assert not at.exception, option


def test_ai_autopilot_runs_a_week():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.sidebar.toggle[1].set_value(True).run()
    sim = [b for b in at.sidebar.button if "Simulate" in b.label][0]
    sim.click().run()
    assert not at.exception


def test_scanner_counts_and_shrinkage():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    at.sidebar.radio[0].set_value("✏️ Stock count").run()
    at.segmented_control(key="sc_mode").set_value("🔫 Scan with barcode scanner").run()
    first = at.session_state.products.iloc[0]
    for _ in range(3):
        at.text_input(key="scan_box").input(first["barcode"]).run()
    assert at.session_state.scan_counts[first["sku"]] == 3
    at.text_input(key="scan_box").input("0000000000000").run()
    assert not at.exception
    save = [b for b in at.button if "Save scanned" in b.label][0]
    save.click().run()
    h = at.session_state.history
    row = h[(h["week"] == h["week"].max()) & (h["sku"] == first["sku"])].iloc[0]
    assert row["closing"] == 3


def test_order_receive_and_supplier_performance():
    at = AppTest.from_file("../app.py", default_timeout=90).run()
    at.sidebar.radio[0].set_value("🧾 Purchase orders").run()
    [b for b in at.button if "Approve" in b.label][0].click().run()
    assert at.session_state.pos and all(p["status"] == "Open" for p in at.session_state.pos)
    before = at.session_state.history["closing"].sum()
    at.sidebar.radio[0].set_value("🚚 Goods in").run()
    at.segmented_control(key="gi_mode").set_value("✍️ Type quantities").run()
    [b for b in at.button if "Confirm delivery" in b.label][0].click().run()
    assert not at.exception
    assert at.session_state.history["closing"].sum() > before
    assert at.session_state.pos[0]["status"] == "Received"
    at.sidebar.toggle[0].set_value(True).run()
    for _ in range(2):
        [b for b in at.sidebar.button if "Simulate" in b.label][0].click().run()
    at.sidebar.radio[0].set_value("🤝 Suppliers").run()
    at.sidebar.radio[0].set_value("📒 Stock ledger").run()
    assert not at.exception
