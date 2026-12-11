"""Unit tests for data loading, validation, cleaning and features (FR1-FR4, SR1)."""

import numpy as np
import pandas as pd
import pytest

from data_utils import (
    FEATURE_COLUMNS,
    MAX_ROWS,
    DataValidationError,
    add_features,
    build_model_frame,
    chronological_split,
    clean_currency,
    clean_data,
    compute_rsi,
    latest_feature_row,
    summary_statistics,
    trend_label,
    validate_upload,
)


def make_raw(rows: int = 200) -> pd.DataFrame:
    """Build a small, valid Nasdaq-style table (newest first, like the real file)."""
    dates = pd.bdate_range("2024-01-02", periods=rows)[::-1]
    close = np.linspace(200, 100, rows)
    return pd.DataFrame({
        "Date": dates.strftime("%m/%d/%Y"),
        "Close/Last": [f"${v:.2f}" for v in close],
        "Volume": np.full(rows, 1_000_000),
        "Open": [f"${v:.2f}" for v in close],
        "High": [f"${v + 1:.2f}" for v in close],
        "Low": [f"${v - 1:.2f}" for v in close],
    })


# FR1: loading and conversion

def test_ut01_currency_text_is_converted():
    out = clean_currency(["$145.86", "$1,234.50", "abc"])
    assert out.iloc[0] == pytest.approx(145.86)
    assert out.iloc[1] == pytest.approx(1234.50)
    assert np.isnan(out.iloc[2])


def test_ut02_full_dataset_loads_1254_numeric_rows(raw_df, clean_df):
    assert len(raw_df) == 1254
    assert len(clean_df) == 1254
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        assert pd.api.types.is_numeric_dtype(clean_df[col])


def test_ut03_rows_are_sorted_oldest_first(clean_df):
    assert clean_df["Date"].is_monotonic_increasing
    assert clean_df["Date"].iloc[0] == pd.Timestamp("2021-07-30")
    assert clean_df["Date"].iloc[-1] == pd.Timestamp("2026-07-29")


# FR2: validation

def test_ut04_missing_column_is_rejected():
    with pytest.raises(DataValidationError, match="missing these columns"):
        clean_data(make_raw().drop(columns=["Volume"]))


def test_ut05_missing_value_is_rejected():
    raw = make_raw()
    raw.loc[5, "Close/Last"] = None
    with pytest.raises(DataValidationError, match="missing or unreadable"):
        clean_data(raw)


def test_ut06_impossible_price_is_rejected():
    raw = make_raw()
    raw.loc[3, "High"] = "$1.00"  # high below low
    with pytest.raises(DataValidationError, match="impossible prices"):
        clean_data(raw)


def test_ut07_duplicate_dates_are_removed():
    raw = make_raw()
    doubled = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)
    assert len(clean_data(doubled)) == len(raw)


def test_ut08_too_many_rows_is_rejected():
    raw = make_raw(MAX_ROWS + 1)
    with pytest.raises(DataValidationError, match="limit"):
        clean_data(raw)


def test_ut09_too_few_rows_is_rejected():
    with pytest.raises(DataValidationError, match="at least"):
        clean_data(make_raw(50))


@pytest.mark.parametrize("name,size,message", [
    ("prices.xlsx", 1000, "Only .csv"),
    ("prices.csv", 0, "empty"),
    ("prices.csv", 6 * 1024 * 1024, "5 MB"),
])
def test_ut10_upload_type_and_size_checks(name, size, message):
    with pytest.raises(DataValidationError, match=message):
        validate_upload(name, size)


def test_ut11_valid_upload_passes():
    validate_upload("prices.CSV", 60_000)  # no exception means pass


# FR3: features match their formulas

def test_ut12_features_match_formulas(clean_df):
    feats = add_features(clean_df)
    i = 100
    close = clean_df["Close"]
    assert feats["Return"].iloc[i] == pytest.approx(close.iloc[i] / close.iloc[i - 1] - 1)
    assert feats["Price_Diff"].iloc[i] == pytest.approx(close.iloc[i] - close.iloc[i - 1])
    assert feats["MA_7"].iloc[i] == pytest.approx(close.iloc[i - 6:i + 1].mean())
    assert feats["MA_30"].iloc[i] == pytest.approx(close.iloc[i - 29:i + 1].mean())
    assert feats["Lag_3"].iloc[i] == pytest.approx(close.iloc[i - 3])
    returns = close.pct_change()
    assert feats["Volatility_30"].iloc[i] == pytest.approx(returns.iloc[i - 29:i + 1].std())


def test_ut13_rsi_stays_between_0_and_100(clean_df):
    rsi = compute_rsi(clean_df["Close"]).dropna()
    assert rsi.between(0, 100).all()


def test_ut14_model_frame_has_no_missing_values_and_at_least_ten_features(clean_df):
    frame = build_model_frame(clean_df)
    assert len(FEATURE_COLUMNS) >= 10
    assert frame[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert len(frame) == 1254 - 30 - 1  # warm-up rows and the last row removed


# FR4: no leakage

def test_ut15_features_do_not_use_future_prices(clean_df):
    """Changing a future price must not change any feature of an earlier day."""
    changed = clean_df.copy()
    changed.loc[600, "Close"] *= 2
    before = add_features(clean_df).iloc[:600][FEATURE_COLUMNS]
    after = add_features(changed).iloc[:600][FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(before, after)


def test_ut16_target_is_tomorrows_close(clean_df):
    frame = build_model_frame(clean_df)
    row = frame.iloc[10]
    nxt = clean_df.loc[clean_df["Date"] > row["Date"], "Close"].iloc[0]
    assert row["Target_Price"] == pytest.approx(nxt)


def test_ut17_split_is_chronological(clean_df):
    train, test = chronological_split(build_model_frame(clean_df), 0.2)
    assert train["Date"].max() < test["Date"].min()
    assert len(test) == pytest.approx(0.2 * (len(train) + len(test)), abs=1)


def test_ut18_invalid_test_size_is_rejected(clean_df):
    with pytest.raises(ValueError):
        chronological_split(build_model_frame(clean_df), 0.9)


# Summary

def test_ut19_summary_statistics(clean_df):
    s = summary_statistics(clean_df)
    assert s["rows"] == 1254
    assert s["last_close"] == pytest.approx(338.19)
    assert s["low_52w"] <= s["last_close"] <= s["high_52w"]
    assert trend_label(clean_df) in {"upward", "downward", "sideways"}


def test_ut20_latest_feature_row_is_last_day(clean_df):
    row = latest_feature_row(clean_df)
    assert row["Date"].iloc[0] == clean_df["Date"].max()
    assert row[FEATURE_COLUMNS].notna().all(axis=None)


def test_ut41_formula_text_in_prices_is_rejected():
    """Spreadsheet formulas or script text in a price cell are never executed; the row is rejected (SR1)."""
    raw = make_raw()
    raw.loc[7, "Open"] = "=cmd|' /C calc'!A0"
    with pytest.raises(DataValidationError, match="missing or unreadable"):
        clean_data(raw)
