# Investment Dashboard

A Streamlit-based investment dashboard that fetches market data from Yahoo Finance and provides portfolio analysis, asset allocation tracking, and technical analysis tools.

## Setup

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Tabs

### Main
Global market overview with live indicators (OMX, Nasdaq, S&P 500, 10Y Treasury), interactive sparkline charts, and a Fed Model comparison of earnings yield vs Treasury yield.

### Portfolio Analysis
Add/remove tickers, view normalised price history, correlation and covariance matrices, and compute expected returns using three methods (Historical, CAPM, DDM) across configurable time horizons.

### Strategic Asset Allocation
Track holdings with entry price, current price, and target allocation. Visualise current vs target allocation with pie charts and a drift analysis table showing rebalancing actions.

### Technical Analysis
Select any ticker for a full technical breakdown: candlestick or line chart with SMA overlays, volume, RSI(14), and MACD(12,26,9) sub-panels. Includes automated pattern analysis, divergence detection, and a scored overall recommendation with trading guidance.

## Project Structure

```
app.py                  Entry point
db/database.py          SQLite schema and CRUD helpers
data/fetcher.py         Yahoo Finance data fetching
data/models.py          Financial models (Fed Model, CAPM, DDM)
views/main_tab.py       Main tab UI
views/portfolio_tab.py  Portfolio Analysis tab UI
views/allocation_tab.py Asset Allocation tab UI
views/analysis_tab.py   Technical Analysis tab UI
```

## Data

All market data is sourced from Yahoo Finance via `yfinance`. Prices are cached in a local SQLite database (`investing.db`).
