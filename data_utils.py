"""
data_utils.py
-------------
Data loading, validation, cleaning and feature engineering for the
AAPL Stock Insight application.

Two secondary datasets are used:
* Apple (AAPL) daily prices downloaded from the Nasdaq historical quotes page
  (the source of the dependent variable and of the price-based inputs);
* The U.S. dollar to pound sterling spot exchange rate (series DEXUSUK),
  published by the Board of Governors of the Federal Reserve System and
  downloaded from FRED, Federal Reserve Bank of St. Louis (an external input).

"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# Constants

#: Columns that the daily price file must contain, in the original order.
REQUIRED_COLUMNS: list[str] = ["Date", "Close/Last", "Volume", "Open", "High", "Low"]

#: Columns that hold prices written as currency text.
PRICE_COLUMNS: list[str] = ["Close/Last", "Open", "High", "Low"]

#: Largest upload accepted by the app (5 MB), matching config.toml.
MAX_UPLOAD_BYTES: int = 5 * 1024 * 1024

#: Largest number of rows accepted from an upload.
MAX_ROWS: int = 10_000

#: Smallest number of rows needed to build the 30-day features.
MIN_ROWS: int = 120

#: Default location of the bundled five-year AAPL dataset.
DEFAULT_DATA_PATH: Path = Path(__file__).resolve().parent / "data" / "HistoricalData.csv"

#: Default location of the bundled GBP/USD exchange-rate dataset.
DEFAULT_FX_PATH: Path = Path(__file__).resolve().parent / "data" / "DEXUSUK.csv"

#: Columns of the FRED download.
FX_DATE_COLUMN: str = "observation_date"
FX_VALUE_COLUMN: str = "DEXUSUK"

#: Independent variables built from Apple's own trading history.
PRICE_FEATURES: list[str] = [
    "Close", "Open", "High", "Low", "Volume",
    "Lag_1", "Lag_2", "Lag_3", "Lag_4", "Lag_5",
    "Return", "Price_Diff", "MA_7", "MA_30",
    "Volatility_7", "Volatility_30", "RSI_14",
]

#: Independent variables built from the exchange rate. Each trading day receives the
#: rate published on the previous business day, so it was public before Apple's close.
FX_FEATURES: list[str] = ["FX_Rate", "FX_Return", "FX_Change_5"]

#: The price-only feature list, used when no exchange rate is attached.
FEATURE_COLUMNS: list[str] = PRICE_FEATURES

#: The two sets of independent variables compared in the study.
FEATURE_SETS: dict[str, str] = {
    "price": "Apple price features only",
    "price_fx": "Apple price features + GBP/USD exchange rate",
}


def feature_columns(feature_set: str = "price_fx") -> list[str]:
    """Return the independent variables used by a feature set."""
    if feature_set == "price":
        return list(PRICE_FEATURES)
    if feature_set == "price_fx":
        return list(PRICE_FEATURES) + list(FX_FEATURES)
    raise ValueError("feature_set must be 'price' or 'price_fx'")

#: The two prediction targets that the user can choose in the sidebar.
TARGET_MODES: dict[str, str] = {
    "price": "Next-day closing price",
    "return": "Next-day percentage change",
}


class DataValidationError(ValueError):
    """Raised when a price file fails validation.

    The message is written in plain English so that it can be shown
    directly to the user of the web app.
    """


# Loading and validation

def clean_currency(values: Iterable) -> pd.Series:
    """Convert currency text such as "$1,234.50" into floats.

    Values that cannot be converted become NaN so that validation can
    report them instead of crashing.
    """
    series = pd.Series(values, dtype="object").astype(str)
    series = series.str.replace("$", "", regex=False).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(series, errors="coerce")


def load_raw_data(source: str | Path | bytes | io.BytesIO | None = None) -> pd.DataFrame:
    """Read a CSV price file from a path, raw bytes or a file-like object."""
    if source is None:
        source = DEFAULT_DATA_PATH
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        return pd.read_csv(source)
    except Exception as exc:  # pandas raises several different error types
        raise DataValidationError(
            "The file could not be read as a CSV file. Please upload a comma-separated price file."
        ) from exc


def validate_upload(file_name: str, file_size: int) -> None:
    """Check an uploaded file's name and size before it is read (SR1)."""
    if not str(file_name).lower().endswith(".csv"):
        raise DataValidationError("Only .csv files are accepted.")
    if file_size <= 0:
        raise DataValidationError("The uploaded file is empty.")
    if file_size > MAX_UPLOAD_BYTES:
        raise DataValidationError("The file is larger than the 5 MB limit.")


def validate_schema(df: pd.DataFrame) -> None:
    """Check the columns and the number of rows of a raw price table (FR2)."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise DataValidationError(
            "The file is missing these columns: " + ", ".join(missing)
            + ". Expected: " + ", ".join(REQUIRED_COLUMNS) + "."
        )
    if len(df) > MAX_ROWS:
        raise DataValidationError(f"The file has {len(df):,} rows; the limit is {MAX_ROWS:,} rows.")
    if len(df) < MIN_ROWS:
        raise DataValidationError(f"The file has only {len(df)} rows; at least {MIN_ROWS} are needed.")


def clean_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean a raw Nasdaq-style price table.

    Steps: check the schema, convert dates and currency text, reject
    missing values, remove duplicate dates and sort the
    rows from oldest to newest. The result has the columns
    Date, Open, High, Low, Close and Volume.
    """
    validate_schema(raw)
    df = raw[REQUIRED_COLUMNS].copy()

    # Dates are written month/day/year in the Nasdaq export.
    df["Date"] = pd.to_datetime(df["Date"].astype(str).str.strip(), format="%m/%d/%Y", errors="coerce")
    for col in PRICE_COLUMNS:
        df[col] = clean_currency(df[col])
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce")
    df = df.rename(columns={"Close/Last": "Close"})

    # Missing or unreadable values are rejected rather than guessed.
    bad_rows = int(df.isna().any(axis=1).sum())
    if bad_rows:
        raise DataValidationError(
            f"{bad_rows} row(s) contain missing or unreadable dates, prices or volumes."
        )

    # Prices must be positive and the high/low range must contain open and close.
    impossible = (
        (df[["Open", "High", "Low", "Close"]] <= 0).any(axis=1)
        | (df["Volume"] < 0)
        | (df["High"] < df["Low"])
        | (df["High"] < df[["Open", "Close"]].max(axis=1))
        | (df["Low"] > df[["Open", "Close"]].min(axis=1))
    )
    if impossible.any():
        raise DataValidationError(
            f"{int(impossible.sum())} row(s) contain impossible prices "
            "(for example a high price below the low price)."
        )

    # Remove repeated trading days and order the series in time.
    df = df.drop_duplicates(subset="Date", keep="first")
    df = df.sort_values("Date").reset_index(drop=True)
    df["Volume"] = df["Volume"].astype("int64")
    return df[["Date", "Open", "High", "Low", "Close", "Volume"]]


def load_and_clean(source: str | Path | bytes | io.BytesIO | None = None) -> pd.DataFrame:
    """Convenience wrapper: read a price file and return the cleaned table."""
    return clean_data(load_raw_data(source))


# Exchange-rate data

def load_exchange_rate(source: str | Path | bytes | io.BytesIO | None = None) -> pd.DataFrame:
    """Load and clean the GBP/USD exchange-rate file downloaded from FRED.

    The file has two columns: observation_date (day/month/year) and DEXUSUK
    (U.S. dollars to one pound). Blank values mark U.S. bank holidays, when no
    rate was published; these rows are removed rather than guessed.
    Returns a table with the columns Date and FX_Rate, oldest first.
    """
    if source is None:
        source = DEFAULT_FX_PATH
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        raw = pd.read_csv(source)
    except Exception as exc:
        raise DataValidationError("The exchange-rate file could not be read as a CSV file.") from exc
    missing = [c for c in (FX_DATE_COLUMN, FX_VALUE_COLUMN) if c not in raw.columns]
    if missing:
        raise DataValidationError("The exchange-rate file is missing these columns: " + ", ".join(missing) + ".")

    fx = pd.DataFrame({
        "Date": pd.to_datetime(raw[FX_DATE_COLUMN].astype(str).str.strip(), format="%d/%m/%Y", errors="coerce"),
        "FX_Rate": pd.to_numeric(raw[FX_VALUE_COLUMN], errors="coerce"),
    })
    if fx["Date"].isna().any():
        raise DataValidationError("Some exchange-rate dates could not be read (expected day/month/year).")
    fx = fx.dropna(subset=["FX_Rate"])                        # holidays: no published rate
    if ((fx["FX_Rate"] <= 0.5) | (fx["FX_Rate"] >= 3.0)).any():
        raise DataValidationError("The exchange-rate file contains implausible GBP/USD values.")
    return fx.drop_duplicates(subset="Date").sort_values("Date").reset_index(drop=True)


def merge_exchange_rate(prices: pd.DataFrame, fx: pd.DataFrame) -> pd.DataFrame:
    """Attach to each trading day the latest exchange rate published BEFORE that day.

    Using strictly earlier dates (allow_exact_matches=False) is a deliberate,
    conservative choice: the Federal Reserve publishes its noon rates with a
    delay, so the previous business day's rate is the latest value an investor
    could rely on at Apple's close. Holidays simply carry the last published
    rate forward; nothing is ever taken from a later date.
    """
    merged = pd.merge_asof(
        prices.sort_values("Date"), fx.sort_values("Date"),
        on="Date", direction="backward", allow_exact_matches=False,
    )
    return merged.reset_index(drop=True)


def load_dataset(price_source=None, fx_source=None) -> pd.DataFrame:
    """Load the cleaned Apple prices with the lagged exchange rate attached."""
    return merge_exchange_rate(load_and_clean(price_source), load_exchange_rate(fx_source))


# Feature engineering

def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index using simple rolling averages of gains and losses."""
    change = close.diff()
    gains = change.clip(lower=0).rolling(window).mean()
    losses = (-change.clip(upper=0)).rolling(window).mean()
    rs = gains / losses.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))

    rsi = rsi.where(~(losses == 0), 100.0)
    return rsi


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add returns, price differences, moving averages, volatility, RSI and lags (FR3).

    Every feature on row t uses only prices from day t or earlier and
    exchange rates published before day t, so no future information can
    leak into the models.
    """
    out = df.copy()
    close = out["Close"]
    out["Return"] = close.pct_change()                      # daily return
    out["Price_Diff"] = close.diff()                        # change in dollars
    out["MA_7"] = close.rolling(7).mean()                   # 7-day moving average
    out["MA_30"] = close.rolling(30).mean()                 # 30-day moving average
    out["Volatility_7"] = out["Return"].rolling(7).std()    # short-term volatility
    out["Volatility_30"] = out["Return"].rolling(30).std()  # monthly volatility
    out["RSI_14"] = compute_rsi(close, 14)                  # momentum indicator
    for lag in range(1, 6):                                 # last five closing prices
        out[f"Lag_{lag}"] = close.shift(lag)
    if "FX_Rate" in out.columns:                            # exchange-rate features
        out["FX_Return"] = out["FX_Rate"].pct_change()      # daily change in GBP/USD
        out["FX_Change_5"] = out["FX_Rate"].pct_change(5)   # one-week change in GBP/USD
    return out


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add the two possible targets: tomorrow's price and tomorrow's % change."""
    out = df.copy()
    out["Target_Price"] = out["Close"].shift(-1)
    out["Target_Return"] = out["Close"].shift(-1) / out["Close"] - 1
    return out


def build_model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Return the table with features and targets, without incomplete rows.

    The first 30 rows (needed to warm up the 30-day features) and the last
    row (which has no "tomorrow" yet) are removed. When the exchange rate is
    present, rows are filtered on ALL features, so that both feature sets are
    trained and tested on exactly the same days and can be compared fairly.
    """
    frame = add_targets(add_features(df))
    needed = feature_columns("price_fx") if "FX_Rate" in frame.columns else feature_columns("price")
    return frame.dropna(subset=needed + ["Target_Price", "Target_Return"]).reset_index(drop=True)


def latest_feature_row(df: pd.DataFrame, feature_set: str = "price") -> pd.DataFrame:
    """Return the most recent day's features, used to forecast the next day."""
    feats = add_features(df).dropna(subset=feature_columns(feature_set))
    return feats.tail(1)


def chronological_split(frame: pd.DataFrame, test_size: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by date: the oldest rows train the models, the newest rows test them (FR4)."""
    if not 0.05 <= test_size <= 0.5:
        raise ValueError("test_size must be between 0.05 and 0.5")
    cut = int(round(len(frame) * (1 - test_size)))
    return frame.iloc[:cut].copy(), frame.iloc[cut:].copy()


# Summary statistics used by the dashboard and reports

def summary_statistics(df: pd.DataFrame) -> dict:
    """Headline figures for the dashboard, the home page and the PDF report."""
    feats = add_features(df)
    last = feats.iloc[-1]
    prev = feats.iloc[-2]
    one_year = feats[feats["Date"] > feats["Date"].max() - pd.Timedelta(days=365)]
    daily_returns = feats["Return"].dropna()
    return {
        "start_date": feats["Date"].min(),
        "end_date": feats["Date"].max(),
        "rows": int(len(feats)),
        "last_close": float(last["Close"]),
        "prev_close": float(prev["Close"]),
        "day_change": float(last["Close"] - prev["Close"]),
        "day_change_pct": float((last["Close"] / prev["Close"] - 1) * 100),
        "high_52w": float(one_year["High"].max()),
        "low_52w": float(one_year["Low"].min()),
        "avg_volume_30d": float(feats["Volume"].tail(30).mean()),
        "ma_7": float(last["MA_7"]),
        "ma_30": float(last["MA_30"]),
        "rsi_14": float(last["RSI_14"]),
        "mean_daily_return_pct": float(daily_returns.mean() * 100),
        "daily_volatility_pct": float(daily_returns.std() * 100),
        "annual_volatility_pct": float(daily_returns.std() * np.sqrt(252) * 100),
        "five_year_change_pct": float((feats["Close"].iloc[-1] / feats["Close"].iloc[0] - 1) * 100),
    } | ({
        "fx_rate": float(feats["FX_Rate"].dropna().iloc[-1]),
        "fx_corr": float(feats[["Return", "FX_Return"]].dropna().corr().iloc[0, 1]),
    } if "FX_Rate" in feats.columns else {})


def trend_label(df: pd.DataFrame) -> str:
    """Describe the current trend in plain English using the moving averages."""
    feats = add_features(df).dropna(subset=["MA_7", "MA_30"])
    last = feats.iloc[-1]
    if last["Close"] > last["MA_30"] and last["MA_7"] > last["MA_30"]:
        return "upward"
    if last["Close"] < last["MA_30"] and last["MA_7"] < last["MA_30"]:
        return "downward"
    return "sideways"
