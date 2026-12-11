"""Unit tests for training, evaluation and prediction (FR5-FR7, NFR5)."""

import numpy as np
import pytest
from sklearn.pipeline import Pipeline

from model_utils import (
    BASELINE_NAME,
    MODEL_NAMES,
    beats_baseline,
    model_from_bytes,
    model_to_bytes,
    predict_next_day,
    regression_metrics,
    to_price,
    train_and_evaluate,
)


def test_ut21_metrics_are_correct_for_known_values():
    m = regression_metrics([100, 102, 104], [101, 101, 105])
    assert m["MAE"] == pytest.approx(1.0)
    assert m["RMSE"] == pytest.approx(1.0)
    assert m["R2"] == pytest.approx(1 - 3 / 8)


def test_ut22_return_predictions_convert_to_prices():
    out = to_price(np.array([0.01, -0.02]), np.array([100.0, 200.0]), "return")
    assert out == pytest.approx([101.0, 196.0])


def test_ut23_three_models_and_a_baseline_are_produced(price_result):
    assert set(price_result.models) == set(MODEL_NAMES)
    assert all(isinstance(m, Pipeline) for m in price_result.models.values())
    assert list(price_result.metrics.index) == MODEL_NAMES + [BASELINE_NAME]
    assert {"MAE", "RMSE", "R2"} <= set(price_result.metrics.columns)


def test_ut24_scaler_is_inside_each_pipeline(price_result):
    for model in price_result.models.values():
        assert list(model.named_steps) == ["scaler", "model"]


def test_ut25_best_model_has_lowest_rmse(price_result, return_result):
    for result in (price_result, return_result):
        rmse = result.metrics.loc[MODEL_NAMES, "RMSE"]
        assert result.best_model_name == rmse.idxmin()


def test_ut26_naive_baseline_equals_todays_close(price_result):
    preds = price_result.predictions
    assert np.allclose(preds[BASELINE_NAME], preds["Close today"])


def test_ut27_results_are_reproducible(clean_df, price_result):
    again = train_and_evaluate(clean_df, target_mode="price", test_size=0.2)
    assert np.allclose(again.metrics.values, price_result.metrics.values)


def test_ut28_next_day_forecast_has_error_range(clean_df, return_result):
    fc = predict_next_day(return_result, clean_df)
    assert list(fc["Model"]) == MODEL_NAMES
    assert fc["Best"].sum() == 1
    assert (fc["Low estimate"] < fc["Predicted close"]).all()
    assert (fc["Predicted close"] < fc["High estimate"]).all()
    assert fc.attrs["close_today"] == pytest.approx(338.19)


def test_ut29_return_mode_keeps_forecasts_near_todays_price(clean_df, return_result):
    fc = predict_next_day(return_result, clean_df)
    assert (fc["Change (%)"].abs() < 10).all()


def test_ut30_saved_model_reloads_and_predicts_the_same(clean_df, return_result):
    from data_utils import FEATURE_COLUMNS, latest_feature_row
    best = return_result.models[return_result.best_model_name]
    reloaded = model_from_bytes(model_to_bytes(best))
    x = latest_feature_row(clean_df)[FEATURE_COLUMNS]
    assert reloaded.predict(x) == pytest.approx(best.predict(x))


def test_ut31_invalid_target_mode_is_rejected(clean_df):
    with pytest.raises(ValueError):
        train_and_evaluate(clean_df, target_mode="volume")


def test_ut32_baseline_comparison_returns_bool(return_result):
    assert isinstance(beats_baseline(return_result), bool)
