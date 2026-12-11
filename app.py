"""
app.py
------
AAPL Stock Insight: A public Streamlit web app that analyses five years of
Apple (AAPL) daily prices and forecasts the next day's closing price with
Linear Regression, Decision Tree and Random Forest regression.

"""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

import viz_utils as viz
from data_utils import (
    DEFAULT_DATA_PATH,
    FEATURE_SETS,
    TARGET_MODES,
    DataValidationError,
    add_features,
    load_and_clean,
    load_exchange_rate,
    merge_exchange_rate,
    summary_statistics,
    trend_label,
    validate_upload,
)
from model_utils import (
    BASELINE_NAME,
    CV_SPLITS,
    MODEL_NAMES,
    beats_baseline,
    compare_feature_sets,
    model_to_bytes,
    predict_next_day,
    significance_vs_baseline,
    train_and_evaluate,
)
from report_utils import build_pdf_report


# Page set-up

st.set_page_config(page_title="AAPL Stock Insight", page_icon="📈", layout="wide")

PAGES = [
    "Home", "Dashboard", "Historical Data", "Stock Analysis", "Prediction",
    "Model Comparison", "Performance Evaluation", "Additional Analysis",
    "Visualisation", "PDF Report",
]

DISCLAIMER = (
    "This tool is for education and decision support only, and not for financial advice. "
    "The models use past prices and the exchange rate only and cannot react to news or company announcements."
)

#: Maximum number of days that the exchange rate can lag behind the latest price before a warning is shown
FX_STALE_DAYS = 7


# Cached data and model functions (NFR1)

# Cache limits (max_entries and ttl) are enforced to prevent excessive consumption of shared server memory 
# by multiple visitors to the public app.

@st.cache_data(max_entries=2, ttl=3600, show_spinner=False)
def load_fx_data() -> pd.DataFrame:
    """Load the bundled GBP/USD exchange rate (FRED series DEXUSUK) once."""
    return load_exchange_rate()


@st.cache_data(max_entries=4, ttl=3600, show_spinner=False)
def load_bundled_data() -> pd.DataFrame:
    """Load the bundled five-year Apple prices with the lagged exchange rate attached."""
    return merge_exchange_rate(load_and_clean(DEFAULT_DATA_PATH), load_fx_data())


@st.cache_data(max_entries=4, ttl=3600, show_spinner=False)
def load_uploaded_data(file_bytes: bytes) -> pd.DataFrame:
    """Load and clean an uploaded price file and attach the exchange rate. Held in memory only."""
    return merge_exchange_rate(load_and_clean(file_bytes), load_fx_data())


@st.cache_resource(max_entries=6, ttl=3600, show_spinner="Training and testing the three models...")
def get_training_result(data_key: str, target_mode: str, test_size: float, feature_set: str, _df: pd.DataFrame):
    """Train the models once per dataset, target, test size and feature set.

    The leading underscore tells Streamlit not to hash the DataFrame; the
    data_key (a SHA-256 fingerprint of the data) identifies it instead.
    """
    return train_and_evaluate(_df, target_mode=target_mode, test_size=test_size, feature_set=feature_set)


def data_fingerprint(df: pd.DataFrame) -> str:
    """Short SHA-256 fingerprint of a DataFrame, used as a cache key."""
    return hashlib.sha256(pd.util.hash_pandas_object(df, index=True).values.tobytes()).hexdigest()[:16]


# Accessibility styling (NFR3)

def apply_accessibility_css(dark: bool, large_text: bool) -> None:
    """Inject CSS for dark mode and larger text."""
    css = ""
    if dark:
        css += """
        .stApp, [data-testid="stHeader"] { background-color: #0E1117; color: #FAFAFA; }
        [data-testid="stSidebar"] { background-color: #262730; }
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label,
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"], [data-testid="stCaptionContainer"] {
            color: #FAFAFA !important; }
        /* Message boxes: dark background and light text keep contrast above 4.5:1 (WCAG 2.2). */
        [data-testid="stAlert"] > div, [data-testid="stAlertContainer"] { background-color: #1E2A38 !important; }
        [data-testid="stAlert"] * { color: #FAFAFA !important; }
        /* Buttons */
        .stButton button, .stDownloadButton button {
            background-color: #262730 !important; color: #FAFAFA !important; border: 1px solid #A0A0A0 !important; }
        .stButton button *, .stDownloadButton button * { color: #FAFAFA !important; }
        /* Metric changes: the arrow shows the direction, so the pill can use one readable colour. */
        [data-testid="stMetricDelta"] { background-color: transparent !important; }
        [data-testid="stMetricDelta"] div, [data-testid="stMetricDelta"] p { color: #F0E442 !important; }
        """
    if large_text:
        css += """
        html, body, .stApp p, .stApp li, .stApp label { font-size: 1.15rem !important; }
        .stApp [data-testid="stMetricValue"], .stApp [data-testid="stMetricValue"] p,
        .stApp [data-testid="stMetricValue"] div { font-size: 2.4rem !important; }
        """
    if css:
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def show_chart(fig, caption: str) -> None:
    """Show a chart with its plain-language caption underneath (NFR2)."""
    st.plotly_chart(fig, width="stretch", theme=None)
    st.caption(caption)


def money(value: float) -> str:
    """Format a number as US dollars."""
    return f"${value:,.2f}"


# Sidebar: navigation, accessibility, model settings and upload

st.sidebar.title("AAPL Stock Insight")
page = st.sidebar.radio("Menu", PAGES, key="page")

st.sidebar.subheader("Accessibility")
dark_mode = st.sidebar.toggle("Dark mode", key="dark_mode")
large_text = st.sidebar.toggle("Larger text", key="large_text")
STYLE = {"dark": dark_mode, "large_text": large_text}
apply_accessibility_css(dark_mode, large_text)

st.sidebar.subheader("Model settings")
target_mode = st.sidebar.selectbox(
    "What to predict", options=list(TARGET_MODES), format_func=TARGET_MODES.get, index=1, key="target_mode",
    help="Predicting the percentage change lets tree models follow prices above their training range.",
)
test_size = st.sidebar.slider("Test size (newest share of days)", 0.10, 0.30, 0.20, 0.05, key="test_size")
feature_set = st.sidebar.selectbox(
    "Inputs (independent variables)", options=list(FEATURE_SETS), format_func=FEATURE_SETS.get, index=1,
    key="feature_set", help="Compare forecasts with and without the GBP/USD exchange rate.",
)

st.sidebar.subheader("Data source")
uploaded = st.sidebar.file_uploader("Upload a newer price file (CSV, max 5 MB)", type=["csv"], key="upload")
st.sidebar.caption("Not financial advice.")


# Load data (bundled file, or a validated upload)

df = load_bundled_data()
data_label = "bundled five-year dataset"
if uploaded is not None:
    try:
        validate_upload(uploaded.name, uploaded.size)
        df = load_uploaded_data(uploaded.getvalue())
        data_label = f"uploaded file '{uploaded.name}'"
        st.sidebar.success(f"Upload accepted: {len(df):,} rows.")
    except DataValidationError as exc:
        st.error(f"The uploaded file was not used. {exc} The bundled dataset is shown instead.")

fx_gap = (df["Date"].max() - load_fx_data()["Date"].max()).days
if fx_gap > FX_STALE_DAYS:
    st.warning(f"The exchange-rate data end {fx_gap} days before the newest price. The most recently published rate "
               "is used instead, which might reduce the reliability of forecasts that include exchange rates.")

stats = summary_statistics(df)
key = data_fingerprint(df)
result = get_training_result(key, target_mode, float(test_size), feature_set, df)
forecasts = predict_next_day(result, df)
best = result.best_model_name
best_metrics = result.metrics.loc[best]


def page_header(title: str, intro: str) -> None:
    """Title and a one-line explanation, as in the page wireframe."""
    st.title(title)
    st.write(intro)


# Pages

if page == "Home":
    page_header("AAPL Stock Insight",
                "A decision-support tool that studies five years of Apple (AAPL) daily prices and "
                "forecasts the next day's closing price with three machine learning models.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest close", money(stats["last_close"]), f"{stats['day_change_pct']:+.2f}%")
    c2.metric("Trading days", f"{stats['rows']:,}")
    c3.metric("Years covered", f"{stats['start_date']:%Y} to {stats['end_date']:%Y}")
    c4.metric("Best model", best)
    st.subheader("What you can do here")
    st.markdown(
        "- **Dashboard**: today's market picture and 52-week range.\n"
        "- **Historical Data**: filter, view and download five years of prices.\n"
        "- **Stock Analysis**: trends, moving averages, momentum (RSI) and volatility.\n"
        "- **Prediction**: tomorrow's forecast from each model, with a typical error range.\n"
        "- **Model Comparison** and **Performance Evaluation**: how accurate each model was (MAE, RMSE, R²).\n"
        "- **Additional Analysis**: daily returns, price differences, averages and volatility.\n"
        "- **Visualisation**: actual against predicted prices, errors, residuals and lag features.\n"
        "- **PDF Report**: a short plain-English summary to download."
    )
    st.subheader("Data used")
    st.markdown(
        "- **Apple share prices:** daily open, high, low, close and volume from the Nasdaq historical "
        "quotes page, 30 July 2021 to 29 July 2026 (the dependent variable and the price-based inputs).\n"
        "- **GBP/USD exchange rate:** U.S. dollars to one pound (series DEXUSUK) published by the Federal "
        "Reserve Board and downloaded from FRED, Federal Reserve Bank of St. Louis, for the same period. "
        "Each day uses the rate published on the previous business day."
    )
    st.subheader("Privacy notice")
    st.info("This public app needs no sign-in, uses no tracking cookies or analytics and collects no "
            "personal data. An uploaded price file is held in memory for your session only and is never saved.")
    st.warning(DISCLAIMER)

elif page == "Dashboard":
    page_header("Market Dashboard", f"An overview of the Apple share price using the {data_label}.")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Latest close", money(stats["last_close"]), f"{stats['day_change']:+.2f} USD")
    c2.metric("52-week high", money(stats["high_52w"]))
    c3.metric("52-week low", money(stats["low_52w"]))
    c4.metric("30-day average volume", f"{stats['avg_volume_30d'] / 1e6:,.1f} M")
    c5.metric("Five-year change", f"{stats['five_year_change_pct']:+.1f}%")
    show_chart(viz.closing_price_chart(df, **STYLE),
               "The blue line shows the closing price each day. Use the buttons to zoom to one month, "
               "six months or one year.")
    left, right = st.columns(2)
    with left:
        show_chart(viz.candlestick_chart(df, **STYLE),
                   "Each candle shows one day's opening, highest, lowest and closing price.")
    with right:
        show_chart(viz.volume_chart(df, **STYLE), "Taller bars mean more shares changed hands that day.")
    st.caption(DISCLAIMER)

elif page == "Historical Data":
    page_header("Historical Data", "Five years of daily prices. Choose dates to filter the table.")
    first, last = df["Date"].min().date(), df["Date"].max().date()
    dates = st.date_input("Date range", value=(first, last), min_value=first, max_value=last, key="hist_dates")
    if isinstance(dates, (list, tuple)) and len(dates) == 2:
        start, end = dates
    else:
        start, end = first, last
        st.info("Choose both a start date and an end date to filter the table.")
    mask = (df["Date"].dt.date >= start) & (df["Date"].dt.date <= end)
    view = df.loc[mask].sort_values("Date", ascending=False)
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows shown", f"{len(view):,}")
    c2.metric("Highest close", money(view["Close"].max()) if len(view) else "-")
    c3.metric("Lowest close", money(view["Close"].min()) if len(view) else "-")
    st.dataframe(view.assign(Date=view["Date"].dt.strftime("%d %b %Y")), width="stretch", hide_index=True)
    st.download_button("Download these rows as CSV", view.to_csv(index=False).encode("utf-8"),
                       file_name="aapl_filtered_prices.csv", mime="text/csv")
    st.caption("Prices are in US dollars. Volume is the number of shares traded.")

elif page == "Stock Analysis":
    page_header("Stock Analysis", "Trends and technical indicators that describe how the price has been moving.")
    trend = trend_label(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current trend", trend.capitalize())
    c2.metric("7-day average", money(stats["ma_7"]))
    c3.metric("30-day average", money(stats["ma_30"]))
    c4.metric("RSI (14 days)", f"{stats['rsi_14']:.0f}")
    show_chart(viz.moving_average_chart(df, **STYLE),
               "When the price and the 7-day average sit above the 30-day average, the trend is usually "
               f"described as upward. Today it looks {trend}.")
    show_chart(viz.rsi_chart(df, **STYLE),
               "RSI measures recent momentum from 0 to 100. Above 70 suggests strong recent buying; "
               "below 30 suggests strong recent selling.")
    show_chart(viz.volatility_chart(df, **STYLE),
               "Volatility shows how much the price jumps around. Higher lines mean riskier, less predictable days.")

elif page == "Prediction":
    page_header("Tomorrow's Price Prediction",
                f"Each model forecasts the next trading day's close from the latest day "
                f"({forecasts.attrs['based_on_date']:%d %B %Y}, close {money(forecasts.attrs['close_today'])}). "
                f"Inputs: {FEATURE_SETS[feature_set]}.")
    cols = st.columns(3)
    for col, (_, row) in zip(cols, forecasts.iterrows()):
        col.metric(row["Model"] + (" (best)" if row["Best"] else ""), money(row["Predicted close"]),
                   f"{row['Change']:+.2f} USD ({row['Change (%)']:+.2f}%) vs today")
    best_row = forecasts.set_index("Model").loc[best]
    st.success(f"**Best model: {best}**. Typical error range: {money(best_row['Low estimate'])} "
               f"to {money(best_row['High estimate'])} (plus or minus its average test error of "
               f"{money(best_metrics['MAE'])}).")
    st.download_button(
        "Download best model (.joblib)", model_to_bytes(result.models[best]),
        file_name=f"best_model_{best.lower().replace(' ', '_')}.joblib", mime="application/octet-stream",
    )
    if not beats_baseline(result):
        st.warning("On the test period the simple 'same as today' forecast was at least as accurate as the "
                   "best model. Treat the forecast as one input among many, not as a signal to trade.")
    show_chart(viz.forecast_chart(df, forecasts, **STYLE),
               "The line shows the last 60 closing prices. The markers show each model's forecast for the "
               "next trading day; the bars show the typical error range.")
    st.caption(DISCLAIMER)

elif page == "Model Comparison":
    page_header("Model Comparison", "The three models side by side, with the naive 'same as today' baseline.")
    table = result.metrics.copy()
    table["Cross-validation RMSE"] = [result.cv_rmse.get(m, float("nan")) for m in table.index]
    st.dataframe(table.style.format({"MAE": "${:,.2f}", "RMSE": "${:,.2f}", "R2": "{:.3f}",
                                     "Cross-validation RMSE": "{:.4f}"}, na_rep="-"),
                 width="stretch")
    st.caption("Lower MAE and RMSE are better; R² closer to 1 is better. Cross-validation RMSE is "
               "measured on the training years in the units of the chosen target.")
    show_chart(viz.error_comparison_chart(result.metrics, **STYLE),
               "Each pair of bars shows a model's average error (MAE) and its error with large misses "
               "weighted more heavily (RMSE). The values are printed on the bars.")
    st.subheader("Tuned settings")
    st.table(pd.DataFrame({"Model": list(result.best_params),
                           "Chosen hyperparameters": [str(p) for p in result.best_params.values()]}))
    st.caption(f"Settings were chosen with {CV_SPLITS}-fold expanding-window cross-validation on the "
               f"{result.train_rows} training days only.")

    st.subheader("Does the exchange rate help?")
    st.write("Each model is trained twice on the same days: once with Apple's price features only and once "
             "with the GBP/USD exchange rate added. A negative change in RMSE means the exchange rate helped.")
    price_only = get_training_result(key, target_mode, float(test_size), "price", df)
    with_fx = get_training_result(key, target_mode, float(test_size), "price_fx", df)
    comparison = compare_feature_sets(price_only, with_fx)
    st.dataframe(comparison.style.format({"RMSE price only": "${:,.2f}", "RMSE with exchange rate": "${:,.2f}",
                                          "Change in RMSE": "{:+.3f}", "DM statistic": "{:.2f}",
                                          "p-value": "{:.3f}"}), width="stretch")
    helped = comparison[(comparison["Change in RMSE"] < 0) & (comparison["p-value"] < 0.05)]
    if helped.empty:
        st.info("No model became significantly more accurate when the exchange rate was added "
                "(Diebold-Mariano test, 5% level).")
    else:
        st.success("Significantly more accurate with the exchange rate: " + ", ".join(helped.index) + ".")
    st.caption("The Diebold-Mariano test checks whether two sets of forecast errors differ by more than chance. "
               "A p-value below 0.05 means the difference is statistically significant.")

elif page == "Performance Evaluation":
    page_header("Performance Evaluation", "How well each model predicted unseen data.")
    st.success(f"Best model: **{best}** (lowest test RMSE: {money(best_metrics['RMSE'])}).")
    for name in MODEL_NAMES + [BASELINE_NAME]:
        m = result.metrics.loc[name]
        st.markdown(f"**{name}**" + (" (best)" if name == best else ""))
        c1, c2, c3 = st.columns(3)
        c1.metric("MAE", money(m["MAE"]))
        c2.metric("RMSE", money(m["RMSE"]))
        c3.metric("R²", f"{m['R2']:.3f}")
    show_chart(viz.r2_chart(result.metrics, **STYLE),
               "R² shows how much of the day-to-day price level each model explains. Because tomorrow's price "
               "is close to today's, even the naive baseline scores highly, so compare models with MAE and RMSE too.")
    st.markdown(
        f"**Test period:** {result.test_period[0]:%d %b %Y} to {result.test_period[1]:%d %b %Y} "
        f"({result.test_rows} days). **Training period:** {result.train_period[0]:%d %b %Y} to "
        f"{result.train_period[1]:%d %b %Y} ({result.train_rows} days)."
    )
    st.info("MAE is the average prediction error in dollars. RMSE also measures errors in dollars. But it gives more weight to larger errors. "
            "R² shows how effective the model is compared to predicting the average price.")
    st.subheader("Is any model really better than 'same as today'?")
    st.dataframe(significance_vs_baseline(result).style.format({"DM statistic": "{:.2f}", "p-value": "{:.3f}"}),
                 width="stretch")
    st.caption("A positive statistic means the model's errors were larger than the naive forecast's. "
               "A p-value below 0.05 means the difference is unlikely to have occurred by chance.")

elif page == "Additional Analysis":
    page_header("Additional Analysis", "Daily returns, price differences, moving averages, volatility measures "
                "and the GBP/USD exchange rate.")
    feats = add_features(df)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Average daily return", f"{stats['mean_daily_return_pct']:.3f}%")
    c2.metric("Daily volatility", f"{stats['daily_volatility_pct']:.2f}%")
    c3.metric("Annual volatility", f"{stats['annual_volatility_pct']:.1f}%")
    c4.metric("Latest daily change", f"{feats['Price_Diff'].iloc[-1]:+.2f} USD")
    show_chart(viz.returns_histogram(df, **STYLE),
               "Most days move less than 2% up or down; the tall bars near zero show stable trading days.")
    show_chart(viz.price_difference_chart(df, **STYLE),
               "Blue bars are rises and red bars are falls; hover to read 'Rise' or 'Fall' and the amount.")
    if "FX_Rate" in feats.columns:
        st.subheader("GBP/USD exchange rate")
        c1, c2 = st.columns(2)
        c1.metric("Latest rate used (USD per GBP)", f"{stats['fx_rate']:.4f}")
        c2.metric("Correlation: Apple and GBP/USD daily changes", f"{stats['fx_corr']:+.3f}")
        show_chart(viz.exchange_rate_chart(df, **STYLE),
                   "The line shows how many US dollars one pound bought. A falling line means a stronger dollar.")
        show_chart(viz.fx_scatter_chart(df, **STYLE),
                   "Each dot is one day. A cloud with no clear slope means the two daily changes moved almost "
                   "independently of each other.")
    recent = feats[["Date", "Close", "Return", "Price_Diff", "MA_7", "MA_30", "Volatility_7", "Volatility_30"]].tail(30)
    recent = recent.sort_values("Date", ascending=False)
    st.subheader("Last 30 trading days")
    st.dataframe(
        recent.assign(Date=recent["Date"].dt.strftime("%d %b %Y"), Return=recent["Return"] * 100,
                      Volatility_7=recent["Volatility_7"] * 100, Volatility_30=recent["Volatility_30"] * 100)
        .rename(columns={"Return": "Return (%)", "Price_Diff": "Difference (USD)", "MA_7": "7-day average",
                         "MA_30": "30-day average", "Volatility_7": "7-day volatility (%)",
                         "Volatility_30": "30-day volatility (%)"}).round(2),
        width="stretch", hide_index=True)

elif page == "Visualisation":
    page_header("Visualisation", "Charts that show how the models behaved and how the price has moved.")
    tabs = st.tabs(["Actual vs predicted", "Error comparison", "Residual plot", "Lag feature",
                    "Stock trend", "Moving averages", "Closing price trend", "Feature importance"])
    with tabs[0]:
        show_chart(viz.actual_vs_predicted_chart(result.predictions, **STYLE),
                   "The solid line is the real next-day close; dashed and dotted lines are the models' forecasts.")
    with tabs[1]:
        show_chart(viz.error_comparison_chart(result.metrics, **STYLE), "Shorter bars mean smaller errors.")
    with tabs[2]:
        model_choice = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(best), key="resid_model")
        show_chart(viz.residual_chart(result.predictions, model_choice, **STYLE),
                   "Points above zero mean the model underestimated the values; below zero, overestimation. A good model "
                   "scatters evenly around zero.")
    with tabs[3]:
        show_chart(viz.lag_feature_chart(df, **STYLE),
                   "Each dot is one day. Dots cluster around the dashed line because today's price is usually close to "
                   "yesterday's, which is why the naive forecast is hard to beat.")
    with tabs[4]:
        show_chart(viz.combined_overview_chart(df, **STYLE), "Price and trading volume share one date axis.")
    with tabs[5]:
        show_chart(viz.moving_average_chart(df, **STYLE), "Averages reduce daily fluctuations to reveal the trend.")
    with tabs[6]:
        show_chart(viz.closing_price_chart(df, **STYLE), "The closing price over the full five years.")
    with tabs[7]:
        show_chart(viz.feature_importance_chart(result.feature_importance, **STYLE),
                   "Longer bars mark the inputs the Random Forest relied on most.")

elif page == "PDF Report":
    page_header("PDF Report", "Create a short, plain-English summary of the market and the forecast.")
    st.write("The report covers recent price movements, risk, tomorrow's forecast and how reliable the models were.")
    if st.button("Create PDF report", type="primary", key="make_pdf"):
        with st.spinner("Writing the report..."):
            st.session_state["pdf_bytes"] = build_pdf_report(df, result, forecasts)
    if "pdf_bytes" in st.session_state:
        st.download_button("Download PDF report", st.session_state["pdf_bytes"],
                           file_name="aapl_stock_summary.pdf", mime="application/pdf")
        st.success("The report is ready to download.")
    st.caption(DISCLAIMER)
