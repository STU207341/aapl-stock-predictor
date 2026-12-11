"""Tests for charts (FR9, FR10, NFR3, NFR4) and the PDF report (FR11)."""

import time

import pytest

import viz_utils as viz
from model_utils import MODEL_NAMES, predict_next_day
from report_utils import build_pdf_report, build_summary_text, safe_text


def test_ut33_all_market_charts_build(clean_df, fx_df):
    for fn in [viz.closing_price_chart, viz.candlestick_chart, viz.volume_chart, viz.moving_average_chart,
               viz.rsi_chart, viz.volatility_chart, viz.returns_histogram, viz.price_difference_chart,
               viz.lag_feature_chart, viz.combined_overview_chart]:
        fig = fn(clean_df)
        assert len(fig.data) >= 1, fn.__name__
    for fn in [viz.exchange_rate_chart, viz.fx_scatter_chart]:   # exchange-rate charts
        fig = fn(fx_df)
        assert len(fig.data) >= 1, fn.__name__


def test_ut34_all_model_charts_build(price_result):
    preds, metrics = price_result.predictions, price_result.metrics
    assert len(viz.actual_vs_predicted_chart(preds).data) == 1 + len(MODEL_NAMES)
    assert len(viz.error_comparison_chart(metrics).data) == 2
    assert len(viz.r2_chart(metrics).data) == 1
    for name in MODEL_NAMES:
        assert len(viz.residual_chart(preds, name).data) == 1
    assert len(viz.feature_importance_chart(price_result.feature_importance).data) == 1


def test_ut35_dark_mode_and_large_text_change_the_chart(clean_df):
    light = viz.closing_price_chart(clean_df)
    dark = viz.closing_price_chart(clean_df, dark=True, large_text=True)
    assert light.layout.paper_bgcolor != dark.layout.paper_bgcolor
    assert dark.layout.font.size > light.layout.font.size


def test_ut36_charts_use_okabe_ito_palette_and_value_labels(price_result):
    palette = set(viz.OKABE_ITO.values())
    assert set(viz.MODEL_COLOURS.values()) <= palette
    bars = viz.error_comparison_chart(price_result.metrics)
    assert all(trace.text is not None for trace in bars.data)  # values printed on bars


def test_ut37_pdf_report_is_valid_and_fast(clean_df, return_result):
    forecasts = predict_next_day(return_result, clean_df)
    start = time.perf_counter()
    pdf = build_pdf_report(clean_df, return_result, forecasts)
    elapsed = time.perf_counter() - start
    assert pdf[:4] == b"%PDF"
    assert len(pdf) > 10_000
    assert elapsed < 10


def test_ut38_summary_text_is_plain_english(clean_df, return_result):
    forecasts = predict_next_day(return_result, clean_df)
    text = build_summary_text(clean_df, return_result, forecasts)
    assert set(text) == {"market", "risk", "forecast", "models"}
    assert return_result.best_model_name in text["forecast"]
    assert "$" in text["forecast"]


def test_ut39_safe_text_handles_unicode():
    assert safe_text("Price – “up” ≥ 5") == 'Price - "up" >= 5'


@pytest.mark.parametrize("mode", ["price", "return"])
def test_ut40_report_works_for_both_targets(clean_df, mode, price_result, return_result):
    result = price_result if mode == "price" else return_result
    pdf = build_pdf_report(clean_df, result, predict_next_day(result, clean_df))
    assert pdf.startswith(b"%PDF")
