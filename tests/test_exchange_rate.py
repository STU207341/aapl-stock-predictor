"""Tests for the GBP/USD exchange-rate input and the feature-set comparison (FR15, FR16)."""

import io

import numpy as np
import pandas as pd
import pytest

from data_utils import (
    DataValidationError,
    FX_FEATURES,
    add_features,
    build_model_frame,
    feature_columns,
    load_exchange_rate,
    merge_exchange_rate,
)
from model_utils import compare_feature_sets, diebold_mariano, predict_next_day, train_and_evaluate


def test_ut42_exchange_rate_file_loads_without_blanks():
    fx = load_exchange_rate()
    assert len(fx) == 1249                       # 1,304 dates minus 55 blank U.S. holidays
    assert fx["FX_Rate"].notna().all()
    assert fx["Date"].is_monotonic_increasing
    assert fx["Date"].iloc[0] == pd.Timestamp("2021-07-30")
    assert fx["Date"].iloc[-1] == pd.Timestamp("2026-07-29")


def test_ut43_holiday_uses_last_published_rate(fx_df):
    # 6 Sep 2021 was a U.S. holiday, so 7 Sep uses the rate of Friday 3 Sep (1.3862).
    row = fx_df.loc[fx_df["Date"] == pd.Timestamp("2021-09-07")]
    assert row["FX_Rate"].iloc[0] == pytest.approx(1.3862)


def test_ut44_rate_is_always_from_an_earlier_day(fx_df):
    fx = load_exchange_rate()
    for _, row in fx_df.dropna(subset=["FX_Rate"]).sample(50, random_state=1).iterrows():
        source_day = fx.loc[fx["Date"] < row["Date"]].iloc[-1]
        assert source_day["FX_Rate"] == pytest.approx(row["FX_Rate"])


def test_ut45_exchange_rate_features_match_formulas(fx_df):
    feats = add_features(fx_df)
    i = 200
    rate = fx_df["FX_Rate"]
    assert feats["FX_Return"].iloc[i] == pytest.approx(rate.iloc[i] / rate.iloc[i - 1] - 1)
    assert feats["FX_Change_5"].iloc[i] == pytest.approx(rate.iloc[i] / rate.iloc[i - 5] - 1)
    assert feature_columns("price_fx")[-3:] == FX_FEATURES


@pytest.mark.parametrize("text,message", [
    ("date,value\n30/07/2021,1.39\n", "missing these columns"),
    ("observation_date,DEXUSUK\n30/07/2021,13.9\n", "implausible"),
    ("observation_date,DEXUSUK\n2021-07-30,1.39\n", "dates could not be read"),
])
def test_ut46_invalid_exchange_rate_file_is_rejected(text, message):
    with pytest.raises(DataValidationError, match=message):
        load_exchange_rate(io.BytesIO(text.encode()))


def test_ut47_both_feature_sets_use_the_same_days(fx_results):
    price_only, with_fx = fx_results
    assert price_only.predictions["Date"].equals(with_fx.predictions["Date"])
    table = compare_feature_sets(price_only, with_fx)
    assert list(table.columns) == ["RMSE price only", "RMSE with exchange rate", "Change in RMSE",
                                   "DM statistic", "p-value"]
    assert table["p-value"].between(0, 1).all()


def test_ut48_diebold_mariano_behaves_as_expected():
    rng = np.random.default_rng(0)
    actual = rng.normal(100, 2, 300)
    same = actual + rng.normal(0, 1, 300)
    assert diebold_mariano(actual, same, same) == {"DM": 0.0, "p_value": 1.0}
    better = actual + rng.normal(0, 0.5, 300)
    worse = actual + rng.normal(0, 3, 300)
    result = diebold_mariano(actual, better, worse)
    assert result["DM"] < 0 and result["p_value"] < 0.05


def test_ut49_exchange_rate_set_needs_the_rate(clean_df):
    with pytest.raises(ValueError, match="exchange rate"):
        train_and_evaluate(clean_df, target_mode="return", feature_set="price_fx")


def test_ut50_forecast_with_exchange_rate(fx_df, fx_results):
    fc = predict_next_day(fx_results[1], fx_df)
    assert len(fc) == 3 and fc["Best"].sum() == 1
    assert fx_results[1].feature_importance["Feature"].isin(FX_FEATURES).any()


def test_ut51_exchange_rate_is_not_needed_for_price_only(fx_df):
    frame = build_model_frame(fx_df)
    assert len(frame) == 1223 and frame[feature_columns("price_fx")].notna().all(axis=None)


def test_ut52_merge_never_uses_same_day_rate():
    prices = pd.DataFrame({"Date": pd.to_datetime(["2024-01-03", "2024-01-04"]), "Close": [1.0, 2.0]})
    fx = pd.DataFrame({"Date": pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
                       "FX_Rate": [1.10, 1.20, 1.30]})
    merged = merge_exchange_rate(prices, fx)
    assert list(merged["FX_Rate"]) == [1.10, 1.20]
