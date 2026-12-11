"""
report_utils.py
---------------
Builds a short PDF report in plain English (FR11).

The report uses fpdf2 for the pages and Matplotlib (static images) for the
two charts, because both run on Streamlit Community Cloud without any extra
system packages.
"""

from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")  # draw charts without a screen
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from fpdf import FPDF  # noqa: E402

from data_utils import FEATURE_SETS, TARGET_MODES, summary_statistics, trend_label  # noqa: E402
from model_utils import BASELINE_NAME, MODEL_NAMES, TrainingResult, beats_baseline  # noqa: E402

DISCLAIMER = (
    "This report is produced by an academic decision-support tool. It is not for financial advice. "
    "The models only use past prices and the GBP/USD exchange rate, so they cannot react to news, earnings or other events."
)


def safe_text(text: str) -> str:
    """Replace characters that the built-in PDF fonts cannot print."""
    replacements = {"–": "-", "—": "-", "’": "'", "‘": "'",
                    "“": '"', "”": '"', "≤": "<=", "≥": ">="}
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text.encode("latin-1", "replace").decode("latin-1")


def _chart_png(draw) -> bytes:
    """Run a Matplotlib drawing function and return the PNG bytes."""
    fig, ax = plt.subplots(figsize=(7.5, 3.2), dpi=120)
    draw(ax)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def build_summary_text(df: pd.DataFrame, result: TrainingResult, forecasts: pd.DataFrame) -> dict[str, str]:
    """Write the report's paragraphs in plain English."""
    s = summary_statistics(df)
    best = result.best_model_name
    best_row = forecasts.set_index("Model").loc[best]
    metrics = result.metrics
    direction = "rise" if best_row["Change"] >= 0 else "fall"
    baseline_sentence = (
        f"The {best} model was slightly more accurate than simply assuming tomorrow's price equals today's."
        if beats_baseline(result) else
        f"However, simply assuming tomorrow's price equals today's was about as accurate or better "
        f"(average error ${metrics.loc[BASELINE_NAME, 'MAE']:.2f}). This suggests that past prices "
        "alone contain little extra information about tomorrow."
    )
    return {
        "market": (
            f"Between {s['start_date']:%d %B %Y} and {s['end_date']:%d %B %Y} the Apple share price moved "
            f"from about ${df['Close'].iloc[0]:.2f} to ${s['last_close']:.2f}, a change of "
            f"{s['five_year_change_pct']:.1f}%. On the last day it closed {abs(s['day_change']):.2f} dollars "
            f"{'higher' if s['day_change'] >= 0 else 'lower'} than the day before. Over the past year it traded "
            f"between ${s['low_52w']:.2f} and ${s['high_52w']:.2f}. The current trend looks {trend_label(df)}: "
            f"the 7-day average is ${s['ma_7']:.2f} and the 30-day average is ${s['ma_30']:.2f}."
        ),
        "risk": (
            f"On a typical day the price moves by about {s['daily_volatility_pct']:.2f}% up or down. "
            f"Over a year this equals a volatility of about {s['annual_volatility_pct']:.1f}%. "
            f"The 14-day RSI is {s['rsi_14']:.0f}; values above 70 are often read as overbought and "
            "values below 30 as oversold."
        ),
        "forecast": (
            f"The best model ({best}) expects the next closing price to be about ${best_row['Predicted close']:.2f}, "
            f"a {direction} of {abs(best_row['Change (%)']):.2f}% from ${forecasts.attrs['close_today']:.2f}. "
            f"Based on its past errors, the real price is likely to be between ${best_row['Low estimate']:.2f} "
            f"and ${best_row['High estimate']:.2f}."
        ),
        "models": (
            f"Three models were tested on {result.test_rows} recent trading days that they had never seen. "
            f"They predicted the {TARGET_MODES[result.target_mode].lower()} using "
            f"{FEATURE_SETS[result.feature_set].lower()}. The {best} model made the smallest "
            f"errors: on average it was ${metrics.loc[best, 'MAE']:.2f} away from the real price "
            f"(RMSE ${metrics.loc[best, 'RMSE']:.2f}, R2 {metrics.loc[best, 'R2']:.3f}). {baseline_sentence}"
        ),
    }


def build_pdf_report(df: pd.DataFrame, result: TrainingResult, forecasts: pd.DataFrame) -> bytes:
    """Create the PDF report and return it as bytes."""
    text = build_summary_text(df, result, forecasts)
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Title block
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 10, "Apple (AAPL) Stock Summary", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, safe_text(f"Created {datetime.now():%d %B %Y %H:%M} | Data to {df['Date'].max():%d %B %Y}"),
             new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    def section(title: str, body: str) -> None:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, safe_text(title), new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6, safe_text(body))
        pdf.ln(2)

    section("1. What happened in the market", text["market"])
    section("2. How risky has it been", text["risk"])
    section("3. Tomorrow's forecast", text["forecast"])
    section("4. How reliable are the models", text["models"])

    # Model table
    pdf.set_font("Helvetica", "B", 10)
    widths = [55, 30, 30, 30, 30]
    for head, w in zip(["Model", "MAE ($)", "RMSE ($)", "R2", "Forecast ($)"], widths):
        pdf.cell(w, 7, head, border=1, align="C")
    pdf.ln()
    pdf.set_font("Helvetica", "", 10)
    fc = forecasts.set_index("Model")
    for name in MODEL_NAMES + [BASELINE_NAME]:
        m = result.metrics.loc[name]
        forecast = f"{fc.loc[name, 'Predicted close']:.2f}" if name in fc.index else f"{forecasts.attrs['close_today']:.2f}"
        label = name + (" (best)" if name == result.best_model_name else "")
        for value, w in zip([label, f"{m['MAE']:.2f}", f"{m['RMSE']:.2f}", f"{m['R2']:.3f}", forecast], widths):
            pdf.cell(w, 7, safe_text(value), border=1, align="C")
        pdf.ln()
    pdf.ln(4)

    # Chart 1: closing price with moving averages
    recent = df.tail(250).copy()
    recent["MA_30"] = recent["Close"].rolling(30).mean()

    def draw_price(ax):
        ax.plot(recent["Date"], recent["Close"], color="#0072B2", label="Close")
        ax.plot(recent["Date"], recent["MA_30"], color="#E69F00", linestyle="--", label="30-day average")
        ax.set_title("Closing price over the last year")
        ax.set_ylabel("USD")
        ax.legend()

    pdf.image(io.BytesIO(_chart_png(draw_price)), w=180)

    # Chart 2: best model against actual prices
    preds = result.predictions

    def draw_preds(ax):
        ax.plot(preds["Date"], preds["Actual"], color="#0072B2", label="Actual")
        ax.plot(preds["Date"], preds[result.best_model_name], color="#D55E00", linestyle="--",
                label=result.best_model_name)
        ax.set_title("Best model against actual prices (test period)")
        ax.set_ylabel("USD")
        ax.legend()

    pdf.image(io.BytesIO(_chart_png(draw_preds)), w=180)

    pdf.ln(3)
    pdf.set_font("Helvetica", "I", 9)
    pdf.multi_cell(0, 5, safe_text(DISCLAIMER))
    return bytes(pdf.output())
