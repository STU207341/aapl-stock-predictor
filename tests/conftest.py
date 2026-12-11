"""Shared test fixtures. Training is slow-ish, so results are cached per session."""

import sys
from pathlib import Path

import pytest

# Make the project modules importable when pytest runs from any folder.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data_utils import DEFAULT_DATA_PATH, load_and_clean, load_dataset, load_raw_data  # noqa: E402
from model_utils import train_and_evaluate  # noqa: E402


@pytest.fixture(scope="session")
def raw_df():
    """The bundled dataset exactly as it is stored on disk."""
    return load_raw_data(DEFAULT_DATA_PATH)


@pytest.fixture(scope="session")
def clean_df():
    """The bundled dataset after cleaning."""
    return load_and_clean(DEFAULT_DATA_PATH)


@pytest.fixture(scope="session")
def price_result(clean_df):
    """Models trained to predict the next-day price."""
    return train_and_evaluate(clean_df, target_mode="price", test_size=0.2)


@pytest.fixture(scope="session")
def return_result(clean_df):
    """Models trained to predict the next-day percentage change."""
    return train_and_evaluate(clean_df, target_mode="return", test_size=0.2)


@pytest.fixture(scope="session")
def fx_df():
    """The bundled Apple prices with the lagged GBP/USD exchange rate attached."""
    return load_dataset()


@pytest.fixture(scope="session")
def fx_results(fx_df):
    """Percentage-change models trained with and without the exchange rate."""
    return (train_and_evaluate(fx_df, target_mode="return", test_size=0.2, feature_set="price"),
            train_and_evaluate(fx_df, target_mode="return", test_size=0.2, feature_set="price_fx"))
