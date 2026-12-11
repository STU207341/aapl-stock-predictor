"""
viz_utils.py
------------
Interactive Plotly charts for the web app.

Accessibility (NFR3, NFR4): every chart uses the colour-blind-friendly
Okabe-Ito palette, changes with the dark-mode switch and the larger-text
switch, and bar charts print their values on the bars so that colour is
never the only way to read the information.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_utils import add_features
from model_utils import BASELINE_NAME, MODEL_NAMES

#: Okabe-Ito colour-blind-safe palette.
OKABE_ITO: dict[str, str] = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

#: One fixed colour per series, used on every page for consistency.
MODEL_COLOURS: dict[str, str] = {
    "Actual": OKABE_ITO["blue"],
    "Linear Regression": OKABE_ITO["orange"],
    "Decision Tree": OKABE_ITO["green"],
    "Random Forest": OKABE_ITO["purple"],
    BASELINE_NAME: OKABE_ITO["grey"],
}

#: Line dash styles give a second, non-colour cue for each series.
MODEL_DASH: dict[str, str] = {
    "Actual": "solid",
    "Linear Regression": "dash",
    "Decision Tree": "dot",
    "Random Forest": "dashdot",
    BASELINE_NAME: "longdash",
}


def style_figure(fig: go.Figure, dark: bool = False, large_text: bool = False,
                 title: str | None = None, height: int = 420) -> go.Figure:
    """Apply the shared theme, font size and layout to a figure."""
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        font={"size": 16 if large_text else 13},
        title={"text": title} if title else None,
        height=height,
        margin={"l": 40, "r": 20, "t": 60 if title else 30, "b": 90},
        legend={"orientation": "h", "yanchor": "top", "y": -0.15, "xanchor": "left", "x": 0},
        hovermode="x unified",
    )
    if dark:
        fig.update_layout(paper_bgcolor="#0E1117", plot_bgcolor="#0E1117")
    return fig



# Market charts

def closing_price_chart(df: pd.DataFrame, **style) -> go.Figure:
    """Closing price trend over the whole period, with a range selector."""
    fig = go.Figure(go.Scatter(x=df["Date"], y=df["Close"], name="Close",
                               line={"color": OKABE_ITO["blue"], "width": 2}))
    fig.update_xaxes(rangeselector={"buttons": [
        {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
        {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
        {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
        {"step": "all", "label": "All"},
    ]})
    fig.update_yaxes(title="Price (USD)")
    return style_figure(fig, title="Closing price trend", **style)


def candlestick_chart(df: pd.DataFrame, days: int = 90, **style) -> go.Figure:
    """Daily open-high-low-close candles for the most recent days."""
    recent = df.tail(days)
    fig = go.Figure(go.Candlestick(
        x=recent["Date"], open=recent["Open"], high=recent["High"],
        low=recent["Low"], close=recent["Close"], name="AAPL",
        increasing_line_color=OKABE_ITO["blue"], decreasing_line_color=OKABE_ITO["vermillion"],
    ))
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title="Price (USD)")
    return style_figure(fig, title=f"Daily price range (last {days} trading days)", **style)


def volume_chart(df: pd.DataFrame, days: int = 250, **style) -> go.Figure:
    """Trading volume for the most recent days."""
    recent = df.tail(days)
    fig = go.Figure(go.Bar(x=recent["Date"], y=recent["Volume"], name="Volume",
                           marker_color=OKABE_ITO["sky_blue"]))
    fig.update_yaxes(title="Shares traded")
    return style_figure(fig, title="Trading volume", height=320, **style)


def moving_average_chart(df: pd.DataFrame, **style) -> go.Figure:
    """Closing price with its 7-day and 30-day moving averages."""
    feats = add_features(df)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=feats["Date"], y=feats["Close"], name="Close",
                             line={"color": OKABE_ITO["blue"], "width": 1.5}))
    fig.add_trace(go.Scatter(x=feats["Date"], y=feats["MA_7"], name="7-day average",
                             line={"color": OKABE_ITO["orange"], "dash": "dash"}))
    fig.add_trace(go.Scatter(x=feats["Date"], y=feats["MA_30"], name="30-day average",
                             line={"color": OKABE_ITO["green"], "dash": "dot", "width": 2.5}))
    fig.update_yaxes(title="Price (USD)")
    return style_figure(fig, title="Moving averages", **style)


def rsi_chart(df: pd.DataFrame, **style) -> go.Figure:
    """14-day RSI with the usual 30 and 70 reference lines."""
    feats = add_features(df)
    fig = go.Figure(go.Scatter(x=feats["Date"], y=feats["RSI_14"], name="RSI (14)",
                               line={"color": OKABE_ITO["purple"]}))
    fig.add_hline(y=70, line_dash="dash", line_color=OKABE_ITO["vermillion"],
                  annotation_text="70: often called overbought")
    fig.add_hline(y=30, line_dash="dash", line_color=OKABE_ITO["green"],
                  annotation_text="30: often called oversold")
    fig.update_yaxes(title="RSI", range=[0, 100])
    return style_figure(fig, title="Relative Strength Index (momentum)", height=340, **style)


def volatility_chart(df: pd.DataFrame, **style) -> go.Figure:
    """Rolling 7-day and 30-day volatility of daily returns, in per cent."""
    feats = add_features(df)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=feats["Date"], y=feats["Volatility_7"] * 100, name="7-day volatility",
                             line={"color": OKABE_ITO["orange"], "dash": "dash"}))
    fig.add_trace(go.Scatter(x=feats["Date"], y=feats["Volatility_30"] * 100, name="30-day volatility",
                             line={"color": OKABE_ITO["blue"], "width": 2.5}))
    fig.update_yaxes(title="Standard deviation of daily returns (%)")
    return style_figure(fig, title="Volatility", height=360, **style)


def returns_histogram(df: pd.DataFrame, **style) -> go.Figure:
    """Distribution of daily returns."""
    feats = add_features(df)
    fig = go.Figure(go.Histogram(x=feats["Return"].dropna() * 100, nbinsx=60, name="Daily return",
                                 marker_color=OKABE_ITO["sky_blue"]))
    fig.update_xaxes(title="Daily return (%)")
    fig.update_yaxes(title="Number of days")
    return style_figure(fig, title="How large are daily moves?", height=360, **style)


def price_difference_chart(df: pd.DataFrame, days: int = 120, **style) -> go.Figure:
    """Daily price differences in dollars, rises and falls marked with text."""
    feats = add_features(df).tail(days)
    colours = [OKABE_ITO["blue"] if v >= 0 else OKABE_ITO["vermillion"] for v in feats["Price_Diff"]]
    fig = go.Figure(go.Bar(x=feats["Date"], y=feats["Price_Diff"], marker_color=colours,
                           name="Price difference",
                           hovertext=["Rise" if v >= 0 else "Fall" for v in feats["Price_Diff"]]))
    fig.update_yaxes(title="Change from previous close (USD)")
    return style_figure(fig, title=f"Daily price differences (last {days} days)", height=360, **style)


def lag_feature_chart(df: pd.DataFrame, **style) -> go.Figure:
    """Scatter of today's close against yesterday's close (lag-1 feature)."""
    feats = add_features(df).dropna(subset=["Lag_1"])
    fig = go.Figure(go.Scattergl(x=feats["Lag_1"], y=feats["Close"], mode="markers", name="Trading day",
                                 marker={"color": OKABE_ITO["blue"], "size": 5, "opacity": 0.6}))
    low, high = feats["Close"].min(), feats["Close"].max()
    fig.add_trace(go.Scatter(x=[low, high], y=[low, high], name="Same as yesterday",
                             line={"color": OKABE_ITO["vermillion"], "dash": "dash"}))
    fig.update_xaxes(title="Yesterday's close (USD)")
    fig.update_yaxes(title="Today's close (USD)")
    fig.update_layout(hovermode="closest")
    return style_figure(fig, title="Lag feature: today against yesterday", **style)



# Model charts

def actual_vs_predicted_chart(predictions: pd.DataFrame, models: list[str] | None = None, **style) -> go.Figure:
    """Actual next-day closes against each model's forecasts on the test period."""
    models = models or MODEL_NAMES
    fig = go.Figure()
    for name in ["Actual"] + models:
        fig.add_trace(go.Scatter(
            x=predictions["Date"], y=predictions[name], name=name,
            line={"color": MODEL_COLOURS[name], "dash": MODEL_DASH[name],
                  "width": 2.5 if name == "Actual" else 1.8},
        ))
    fig.update_yaxes(title="Next-day close (USD)")
    return style_figure(fig, title="Actual against predicted prices (test period)", **style)


def error_comparison_chart(metrics: pd.DataFrame, **style) -> go.Figure:
    """Grouped bars of MAE and RMSE for each model, with values printed on the bars."""
    fig = go.Figure()
    for metric, colour, pattern in [("MAE", OKABE_ITO["sky_blue"], ""), ("RMSE", OKABE_ITO["blue"], "/")]:
        fig.add_trace(go.Bar(
            x=metrics.index, y=metrics[metric], name=metric, marker_color=colour,
            marker_pattern_shape=pattern, text=[f"${v:,.2f}" for v in metrics[metric]],
            textposition="outside",
        ))
    fig.update_layout(barmode="group", hovermode="closest")
    fig.update_yaxes(title="Error (USD) - lower is better")
    return style_figure(fig, title="Error comparison", **style)


def r2_chart(metrics: pd.DataFrame, **style) -> go.Figure:
    """R² of each model with the value printed on each bar."""
    fig = go.Figure(go.Bar(
        x=metrics.index, y=metrics["R2"], marker_color=[MODEL_COLOURS.get(m, OKABE_ITO["grey"]) for m in metrics.index],
        text=[f"{v:.3f}" for v in metrics["R2"]], textposition="outside", name="R²",
    ))
    fig.update_layout(hovermode="closest")
    fig.update_yaxes(title="R² - higher is better")
    return style_figure(fig, title="R² comparison", height=360, **style)


def residual_chart(predictions: pd.DataFrame, model: str, **style) -> go.Figure:
    """Residuals (actual minus predicted) over time for one model."""
    residuals = predictions["Actual"] - predictions[model]
    fig = go.Figure(go.Scatter(x=predictions["Date"], y=residuals, mode="markers", name="Residual",
                               marker={"color": MODEL_COLOURS[model], "size": 6}))
    fig.add_hline(y=0, line_dash="dash", line_color=OKABE_ITO["grey"])
    fig.update_yaxes(title="Actual minus predicted (USD)")
    fig.update_layout(hovermode="closest")
    return style_figure(fig, title=f"Residual plot: {model}", height=380, **style)


def forecast_chart(df: pd.DataFrame, forecasts: pd.DataFrame, days: int = 60, **style) -> go.Figure:
    """Recent closing prices with each model's next-day forecast and error bar."""
    recent = df.tail(days)
    next_day = recent["Date"].iloc[-1] + pd.offsets.BDay(1)
    fig = go.Figure(go.Scatter(x=recent["Date"], y=recent["Close"], name="Close",
                               line={"color": MODEL_COLOURS["Actual"], "width": 2}))
    symbols = {"Linear Regression": "diamond", "Decision Tree": "square", "Random Forest": "triangle-up"}
    for _, row in forecasts.iterrows():
        half = row["Predicted close"] - row["Low estimate"]
        fig.add_trace(go.Scatter(
            x=[next_day], y=[row["Predicted close"]], mode="markers", name=row["Model"],
            marker={"color": MODEL_COLOURS[row["Model"]], "size": 12, "symbol": symbols[row["Model"]]},
            error_y={"type": "constant", "value": half, "visible": True},
        ))
    fig.update_yaxes(title="Price (USD)")
    return style_figure(fig, title="Recent prices and next-day forecasts", **style)


def feature_importance_chart(importance: pd.DataFrame, top: int = 10, **style) -> go.Figure:
    """Horizontal bars of the Random Forest's most important features."""
    data = importance.head(top).iloc[::-1]
    fig = go.Figure(go.Bar(x=data["Importance"], y=data["Feature"], orientation="h",
                           marker_color=OKABE_ITO["purple"], text=[f"{v:.2f}" for v in data["Importance"]],
                           textposition="outside", name="Importance"))
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Share of the forest's decisions")
    return style_figure(fig, title="Which inputs matter most (Random Forest)", height=400, **style)


def combined_overview_chart(df: pd.DataFrame, **style) -> go.Figure:
    """Price and volume in one figure with a shared date axis."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.7, 0.3], vertical_spacing=0.05)
    fig.add_trace(go.Scatter(x=df["Date"], y=df["Close"], name="Close",
                             line={"color": OKABE_ITO["blue"]}), row=1, col=1)
    fig.add_trace(go.Bar(x=df["Date"], y=df["Volume"], name="Volume",
                         marker_color=OKABE_ITO["sky_blue"]), row=2, col=1)
    return style_figure(fig, title="Price and volume", height=480, **style)



# Exchange-rate charts

def exchange_rate_chart(df: pd.DataFrame, **style) -> go.Figure:
    """GBP/USD rate (U.S. dollars to one pound) used by the models."""
    data = df.dropna(subset=["FX_Rate"])
    fig = go.Figure(go.Scatter(x=data["Date"], y=data["FX_Rate"], name="USD per GBP",
                               line={"color": OKABE_ITO["green"], "width": 2}))
    fig.update_yaxes(title="U.S. dollars to one pound")
    return style_figure(fig, title="GBP/USD exchange rate (previous business day)", height=360, **style)


def fx_scatter_chart(df: pd.DataFrame, **style) -> go.Figure:
    """Apple's daily return against the daily change in GBP/USD."""
    feats = add_features(df).dropna(subset=["Return", "FX_Return"])
    fig = go.Figure(go.Scattergl(x=feats["FX_Return"] * 100, y=feats["Return"] * 100, mode="markers",
                                 name="Trading day",
                                 marker={"color": OKABE_ITO["purple"], "size": 5, "opacity": 0.6}))
    fig.update_xaxes(title="Daily change in GBP/USD (%)")
    fig.update_yaxes(title="Apple daily return (%)")
    fig.update_layout(hovermode="closest")
    return style_figure(fig, title="Apple returns against exchange-rate changes", height=380, **style)
