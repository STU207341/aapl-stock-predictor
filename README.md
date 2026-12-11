# AAPL Stock Insight

A public Streamlit web app that studies five years of Apple (AAPL) daily share prices and forecasts the next trading day's closing price with **Linear Regression**, **Decision Tree** and **Random Forest** regression. It tests whether adding the **GBP/USD exchange rate** improves the forecasts beyond Apple's own price history, and compares every model with a naive "same as today" forecast using the Diebold-Mariano test.

> This tool is for education and decision support only, and not for financial advice.

## Features
Ten pages: Home, Dashboard, Historical Data, Stock Analysis, Prediction, Model Comparison, Performance Evaluation, Additional Analysis, Visualisation and PDF Report. The sidebar offers dark mode, larger text, the prediction target, the independent variables (price only, or price + exchange rate), the test size and an optional CSV upload of a newer Nasdaq price file (5 MB and 10,000-row limits; held in memory only).

## Data
| File | Source | Content |
|---|---|---|
| `data/HistoricalData.csv` | Nasdaq historical quotes for AAPL | Date, close, volume, open, high, low; 30 Jul 2021 to 29 Jul 2026 (1,254 trading days) |
| `data/DEXUSUK.csv` | FRED, Federal Reserve Bank of St. Louis (series DEXUSUK, Federal Reserve Board H.10 release) | US dollars per pound sterling; same period |

Each trading day uses only the exchange rate published on the previous business day, so no future information enters the models.

## Project files
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface (ten pages and the sidebar) |
| `data_utils.py` | Loading, validation, cleaning, exchange-rate alignment and feature engineering |
| `model_utils.py` | Training, tuning, evaluation, Diebold-Mariano tests, feature-set comparison and prediction |
| `viz_utils.py` | Interactive Plotly charts (Okabe-Ito palette, dark mode) |
| `report_utils.py` | Plain-English PDF report (fpdf2 and Matplotlib) |
| `notebooks/AAPL_Stock_Prediction.ipynb` | Google Colab notebook: tests, experiments and GitHub push |
| `tests/` | 78 automated pytest tests (unit and functional) |
| `.streamlit/config.toml` | Upload limit, XSRF protection, privacy and theme settings |

## Run locally
```bash
pip install -r requirements.txt
python -m pytest
streamlit run app.py
```
