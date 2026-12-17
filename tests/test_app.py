"""Smoke test: every page renders and the main buttons work."""

from streamlit.testing.v1 import AppTest

PAGES = ["Dashboard", "Weekly order", "Stock count", "Smart targets",
         "Product insights", "Overstock", "Manual vs Stockvane", "About"]


def test_all_pages_render():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    for page in PAGES:
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page


def test_simulate_week_and_apply_targets():
    at = AppTest.from_file("../app.py", default_timeout=60).run()
    weeks_before = at.session_state.history["week"].max()
    at.sidebar.radio[0].set_value("Smart targets").run()
    apply = [b for b in at.button if b.label == "Apply selected targets"][0]
    apply.click().run()
    assert not at.exception
    sim = [b for b in at.sidebar.button if "Simulate" in b.label][0]
    sim.click().run()
    assert at.session_state.history["week"].max() == weeks_before + 1
