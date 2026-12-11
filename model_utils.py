"""
model_utils.py
--------------
Training, tuning, evaluation and prediction for the three regression
models (Linear Regression, Decision Tree and Random Forest) and the
naive "same as today" baseline.
"""

from __future__ import annotations

import io
import time
from dataclasses import dataclass, field

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from scipy import stats

from data_utils import (
    FEATURE_SETS,
    build_model_frame,
    chronological_split,
    feature_columns,
    latest_feature_row,
)

#: Fixed seed so that every run gives the same results (NFR5).
RANDOM_STATE: int = 42

#: Number of expanding-window folds used for time-series cross-validation.
CV_SPLITS: int = 5

#: Display names of the three models, in a fixed order.
MODEL_NAMES: list[str] = ["Linear Regression", "Decision Tree", "Random Forest"]

#: Name of the naive benchmark forecast.
BASELINE_NAME: str = "Naive baseline"


def build_search_spaces() -> dict[str, tuple[Pipeline, dict]]:
    """Create each model inside a Pipeline with its hyperparameter grid.

    The StandardScaler sits inside the Pipeline, so during cross-validation
    it is fitted on the training folds only and never sees test data.
    The grids are kept small so that training finishes in seconds on the
    free Streamlit Community Cloud server.
    """
    return {
        "Linear Regression": (
            Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            {"model__fit_intercept": [True, False]},
        ),
        "Decision Tree": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", DecisionTreeRegressor(random_state=RANDOM_STATE))]),
            {"model__max_depth": [3, 5, 8, None], "model__min_samples_leaf": [1, 5, 10]},
        ),
        "Random Forest": (
            Pipeline([("scaler", StandardScaler()),
                      ("model", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))]),
            {"model__max_depth": [5, 10, None], "model__min_samples_leaf": [1, 5]},
        ),
    }


def regression_metrics(actual, predicted) -> dict[str, float]:
    """Return MAE, RMSE and R² for one set of predictions."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    return {
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(mean_squared_error(actual, predicted))),
        "R2": float(r2_score(actual, predicted)),
    }


def diebold_mariano(actual, pred_a, pred_b) -> dict[str, float]:
    """Diebold-Mariano test of equal accuracy for two one-step-ahead forecasts.

    The loss is the squared error. A positive statistic means forecast A has
    larger errors than forecast B. For one-step-ahead forecasts the loss
    differential is assumed to have no autocorrelation.
    Returns the statistic and the two-sided p-value.
    """
    actual = np.asarray(actual, dtype=float)
    d = (actual - np.asarray(pred_a, dtype=float)) ** 2 - (actual - np.asarray(pred_b, dtype=float)) ** 2
    var = d.var(ddof=1)
    if var == 0:
        return {"DM": 0.0, "p_value": 1.0}
    dm = d.mean() / np.sqrt(var / len(d))
    return {"DM": float(dm), "p_value": float(2 * (1 - stats.norm.cdf(abs(dm))))}


def to_price(pred: np.ndarray, close_today: np.ndarray, target_mode: str) -> np.ndarray:
    """Convert model output to a price, so both target modes are compared fairly."""
    if target_mode == "return":
        return close_today * (1 + pred)
    return pred


@dataclass
class TrainingResult:
    """Everything the app needs after training, kept together in one object."""

    target_mode: str
    test_size: float
    feature_set: str
    models: dict[str, Pipeline]
    best_params: dict[str, dict]
    cv_rmse: dict[str, float]
    metrics: pd.DataFrame
    predictions: pd.DataFrame
    best_model_name: str
    train_rows: int
    test_rows: int
    train_period: tuple
    test_period: tuple
    training_seconds: float
    feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)


def train_and_evaluate(df: pd.DataFrame, target_mode: str = "price", test_size: float = 0.2,
                       feature_set: str = "price") -> TrainingResult:
    """Train, tune and test the three models on a cleaned price table (FR5, FR6).

    feature_set selects the independent variables: "price" (Apple's own
    trading history) or "price_fx" (the same plus the GBP/USD exchange rate).

    1. Build features and targets, then split by date.
    2. Tune each Pipeline with GridSearchCV and TimeSeriesSplit on the training rows.
    3. Predict the unseen test rows and convert predictions to prices.
    4. Score every model and the naive baseline with MAE, RMSE and R².
    5. Choose the model with the lowest test RMSE as the best model.
    """
    if target_mode not in ("price", "return"):
        raise ValueError("target_mode must be 'price' or 'return'")
    if feature_set not in FEATURE_SETS:
        raise ValueError("feature_set must be 'price' or 'price_fx'")
    if feature_set == "price_fx" and "FX_Rate" not in df.columns:
        raise ValueError("The price_fx feature set needs the exchange rate; load data with load_dataset().")
    columns = feature_columns(feature_set)
    start = time.perf_counter()

    frame = build_model_frame(df)
    train, test = chronological_split(frame, test_size)
    target_col = "Target_Price" if target_mode == "price" else "Target_Return"
    x_train, y_train = train[columns], train[target_col]
    x_test = test[columns]
    actual_price = test["Target_Price"].to_numpy()
    close_today = test["Close"].to_numpy()

    models, best_params, cv_rmse = {}, {}, {}
    predictions = pd.DataFrame({
        "Date": test["Date"].to_numpy(),              # day the forecast was made
        "Close today": close_today,
        "Actual": actual_price,                        # tomorrow's real close
        BASELINE_NAME: close_today,                    # "same as today" forecast
    })

    for name, (pipeline, grid) in build_search_spaces().items():
        search = GridSearchCV(
            pipeline, grid,
            cv=TimeSeriesSplit(n_splits=CV_SPLITS),
            scoring="neg_root_mean_squared_error",
            n_jobs=1,
        )
        search.fit(x_train, y_train)
        models[name] = search.best_estimator_
        best_params[name] = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
        cv_rmse[name] = float(-search.best_score_)
        raw_pred = search.best_estimator_.predict(x_test)
        predictions[name] = to_price(raw_pred, close_today, target_mode)

    rows = []
    for name in MODEL_NAMES + [BASELINE_NAME]:
        row = {"Model": name}
        row.update(regression_metrics(actual_price, predictions[name]))
        rows.append(row)
    metrics = pd.DataFrame(rows).set_index("Model")

    # Best model = lowest test RMSE among the three machine learning models.
    best_model_name = metrics.loc[MODEL_NAMES, "RMSE"].idxmin()

    # Feature importance from the Random Forest helps explain the models.
    rf = models["Random Forest"].named_steps["model"]
    importance = pd.DataFrame({"Feature": columns, "Importance": rf.feature_importances_})
    importance = importance.sort_values("Importance", ascending=False).reset_index(drop=True)

    return TrainingResult(
        target_mode=target_mode,
        test_size=test_size,
        feature_set=feature_set,
        models=models,
        best_params=best_params,
        cv_rmse=cv_rmse,
        metrics=metrics,
        predictions=predictions,
        best_model_name=str(best_model_name),
        train_rows=len(train),
        test_rows=len(test),
        train_period=(train["Date"].min(), train["Date"].max()),
        test_period=(test["Date"].min(), test["Date"].max()),
        training_seconds=time.perf_counter() - start,
        feature_importance=importance,
    )


def predict_next_day(result: TrainingResult, df: pd.DataFrame) -> pd.DataFrame:
    """Forecast the next trading day's close with every model (FR7).

    Each forecast is returned with its change from today and a typical
    error range based on that model's test MAE.
    """
    columns = feature_columns(result.feature_set)
    latest = latest_feature_row(df, result.feature_set)
    close_today = float(latest["Close"].iloc[0])
    rows = []
    for name in MODEL_NAMES:
        raw = result.models[name].predict(latest[columns])
        price = float(to_price(raw, np.array([close_today]), result.target_mode)[0])
        mae = float(result.metrics.loc[name, "MAE"])
        rows.append({
            "Model": name,
            "Predicted close": price,
            "Change": price - close_today,
            "Change (%)": (price / close_today - 1) * 100,
            "Low estimate": price - mae,
            "High estimate": price + mae,
            "Best": name == result.best_model_name,
        })
    out = pd.DataFrame(rows)
    out.attrs["close_today"] = close_today
    out.attrs["based_on_date"] = latest["Date"].iloc[0]
    return out


def model_to_bytes(model: Pipeline) -> bytes:
    """Serialise a fitted Pipeline with joblib so it can be downloaded."""
    buffer = io.BytesIO()
    joblib.dump(model, buffer)
    return buffer.getvalue()


def model_from_bytes(data: bytes) -> Pipeline:
    """Load a Pipeline that was saved with model_to_bytes."""
    return joblib.load(io.BytesIO(data))


def beats_baseline(result: TrainingResult) -> bool:
    """True when the best model has a lower test RMSE than the naive baseline."""
    best_rmse = result.metrics.loc[result.best_model_name, "RMSE"]
    return bool(best_rmse < result.metrics.loc[BASELINE_NAME, "RMSE"])


def significance_vs_baseline(result: TrainingResult) -> pd.DataFrame:
    """Diebold-Mariano test of each model against the naive forecast on the test period."""
    p = result.predictions
    rows = []
    for name in MODEL_NAMES:
        test = diebold_mariano(p["Actual"], p[name], p[BASELINE_NAME])
        rows.append({"Model": name, "DM statistic": test["DM"], "p-value": test["p_value"]})
    return pd.DataFrame(rows).set_index("Model")


def compare_feature_sets(price_only: TrainingResult, with_fx: TrainingResult) -> pd.DataFrame:
    """The study's central comparison: does adding the exchange rate improve each model?

    Both results must use the same target and test size, so the test days are
    identical. A negative change in RMSE means the exchange rate helped; the
    Diebold-Mariano p-value shows whether the difference is statistically significant.
    """
    if price_only.target_mode != with_fx.target_mode or price_only.test_size != with_fx.test_size:
        raise ValueError("Both results must use the same target and test size.")
    if not price_only.predictions["Date"].equals(with_fx.predictions["Date"]):
        raise ValueError("Both results must be tested on the same days.")
    actual = with_fx.predictions["Actual"]
    rows = []
    for name in MODEL_NAMES:
        rmse_a = price_only.metrics.loc[name, "RMSE"]
        rmse_b = with_fx.metrics.loc[name, "RMSE"]
        test = diebold_mariano(actual, with_fx.predictions[name], price_only.predictions[name])
        rows.append({
            "Model": name,
            "RMSE price only": rmse_a,
            "RMSE with exchange rate": rmse_b,
            "Change in RMSE": rmse_b - rmse_a,
            "DM statistic": test["DM"],
            "p-value": test["p_value"],
        })
    return pd.DataFrame(rows).set_index("Model")
