"""Functional tests that run the real Streamlit app headlessly with AppTest.

Each test opens a page through the sidebar menu and checks that it shows
its key content without raising an exception (FR6-FR13, NFR3, FR14).
"""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
TIMEOUT = 180


def open_page(name: str) -> AppTest:
    """Start the app, choose a page in the sidebar and run it."""
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    at.sidebar.radio(key="page").set_value(name).run()
    assert not at.exception, at.exception
    return at


def all_text(at: AppTest) -> str:
    """Join the visible text of the page so it can be searched."""
    parts = [m.value for m in at.markdown] + [t.value for t in at.title] + [c.value for c in at.caption]
    parts += [e.value for e in at.info] + [e.value for e in at.success] + [e.value for e in at.warning]
    return " ".join(str(p) for p in parts)


def test_ft01_home_page_shows_overview_and_privacy_notice():
    at = open_page("Home")
    assert at.main.title[0].value == "AAPL Stock Insight"
    assert len(at.metric) == 4
    assert "collects no personal data" in all_text(at)


def test_ft02_menu_lists_ten_pages():
    at = AppTest.from_file(APP, default_timeout=TIMEOUT)
    at.run()
    assert len(at.sidebar.radio(key="page").options) == 10


@pytest.mark.parametrize("page", [
    "Dashboard", "Historical Data", "Stock Analysis", "Prediction", "Model Comparison",
    "Performance Evaluation", "Additional Analysis", "Visualisation", "PDF Report",
])
def test_ft03_every_page_opens_without_errors(page):
    at = open_page(page)
    assert len(at.main.title) == 1


def test_ft04_dashboard_shows_key_metrics():
    at = open_page("Dashboard")
    labels = [m.label for m in at.metric]
    assert "52-week high" in labels and "52-week low" in labels


def test_ft05_historical_data_has_table_and_filter():
    at = open_page("Historical Data")
    assert len(at.dataframe) == 1
    assert at.dataframe[0].value.shape[0] == 1254
    assert len(at.date_input) == 1


def test_ft06_prediction_shows_three_forecasts_and_best_model():
    at = open_page("Prediction")
    assert len(at.metric) == 3
    assert "Best model" in all_text(at)
    assert "Typical error range" in all_text(at)


def test_ft07_performance_page_highlights_best_model():
    at = open_page("Performance Evaluation")
    assert "Best model" in at.success[0].value
    assert len(at.metric) == 12  # three metrics for three models and the baseline


def test_ft08_target_mode_switch_retrains_models():
    at = open_page("Model Comparison")
    at.sidebar.selectbox(key="target_mode").set_value("price").run()
    assert not at.exception
    at.sidebar.selectbox(key="target_mode").set_value("return").run()
    assert not at.exception


def test_ft09_dark_mode_and_larger_text_switches_work():
    at = open_page("Dashboard")
    at.sidebar.toggle(key="dark_mode").set_value(True).run()
    at.sidebar.toggle(key="large_text").set_value(True).run()
    assert not at.exception
    css = " ".join(m.value for m in at.markdown if "<style>" in m.value)
    assert "#0E1117" in css and "1.15rem" in css


def test_ft10_pdf_report_is_created():
    at = open_page("PDF Report")
    at.button(key="make_pdf").click().run()
    assert not at.exception
    assert "ready to download" in at.success[0].value


def test_ft11_disclaimer_replaces_any_trading_feature():
    """FR14 (Won't): there is no trading or advice feature, only a disclaimer."""
    at = open_page("Prediction")
    text = all_text(at).lower()
    assert "not financial advice" in text
    assert not [b for b in at.button if "buy" in b.label.lower() or "sell" in b.label.lower()]


def test_ft12_feature_set_switch_and_comparison_table():
    """FR15, FR16: the inputs can be switched and the exchange-rate comparison is shown."""
    at = open_page("Model Comparison")
    at.sidebar.selectbox(key="feature_set").set_value("price").run()
    assert not at.exception
    at.sidebar.selectbox(key="feature_set").set_value("price_fx").run()
    assert not at.exception
    assert len(at.dataframe) == 2              # metrics table and feature-set comparison
    assert "Does the exchange rate help?" in " ".join(h.value for h in at.subheader)


def test_ft13_additional_analysis_shows_exchange_rate():
    at = open_page("Additional Analysis")
    labels = [m.label for m in at.metric]
    assert "Latest rate used (USD per GBP)" in labels
