"""Smoke test: every page renders and the main buttons work."""

from streamlit.testing.v1 import AppTest

PAGES = ["📊 Dashboard", "📈 Sales history", "🔮 AI forecast", "🧾 Weekly order",
         "✏️ Stock count", "🎯 Smart targets", "🔍 Product insights", "📦 Overstock",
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
