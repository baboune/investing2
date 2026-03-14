import streamlit as st
import yfinance as yf
import pandas as pd

from data.fetcher import fetch_price_history


# ── Fed Model ──────────────────────────────────────────────────────────────────

@st.cache_data(ttl=600)
def compute_fed_model():
    """Earnings yield (E/P of S&P 500) vs 10-year Treasury yield."""

    def _resample_monthly(series: pd.Series) -> pd.Series:
        try:
            return series.resample("ME").last().dropna()
        except ValueError:
            return series.resample("M").last().dropna()

    sp500_hist = yf.Ticker("^GSPC").history(period="10y")["Close"]
    tnx_hist   = yf.Ticker("^TNX").history(period="10y")["Close"]
    spy_hist   = yf.Ticker("SPY").history(period="10y")["Close"]

    if sp500_hist.empty or tnx_hist.empty or spy_hist.empty:
        raise ValueError("One or more data sources returned empty data.")

    for s in (sp500_hist, tnx_hist, spy_hist):
        s.index = pd.to_datetime(s.index).tz_localize(None)

    sp_monthly  = _resample_monthly(sp500_hist)
    tnx_monthly = _resample_monthly(tnx_hist)
    spy_monthly = _resample_monthly(spy_hist)

    df = pd.DataFrame({"sp500": sp_monthly, "tnx": tnx_monthly}).dropna()
    if df.empty:
        raise ValueError("No overlapping monthly data between S&P 500 and Treasury yield.")

    spy_info = yf.Ticker("SPY").info
    trailing_pe = spy_info.get("trailingPE") or 25.0
    earnings_yield_latest = 100.0 / trailing_pe

    spy_aligned = spy_monthly.reindex(df.index, method="nearest").dropna()
    df = df.loc[df.index.isin(spy_aligned.index)]
    spy_aligned = spy_aligned.loc[df.index]

    last_spy = spy_aligned.iloc[-1]
    if last_spy == 0:
        raise ValueError("SPY last price is zero — cannot scale earnings yield.")

    price_ratio = spy_aligned / last_spy
    df["earnings_yield"] = earnings_yield_latest / price_ratio
    df["treasury_yield"] = df["tnx"]
    df["spread"] = df["earnings_yield"] - df["treasury_yield"]

    return df, earnings_yield_latest, earnings_yield_latest


# ── Expected return models ─────────────────────────────────────────────────────

def historical_return(prices: pd.Series) -> float:
    if len(prices) < 2:
        return float("nan")
    total = (prices.iloc[-1] / prices.iloc[0]) - 1
    years = (prices.index[-1] - prices.index[0]).days / 365.25
    if years <= 0:
        return float("nan")
    return ((1 + total) ** (1 / years) - 1) * 100


def capm_return(ticker: str, days: int, rf: float = None) -> float:
    """CAPM: E(R) = Rf + beta * (Rm - Rf)"""
    if rf is None:
        rf = getattr(yf.Ticker("^TNX").fast_info, "last_price", 4.5) / 100
    market = fetch_price_history("SPY", days)
    asset  = fetch_price_history(ticker, days)
    if market.empty or asset.empty:
        return float("nan")
    mret   = market.pct_change().dropna()
    aret   = asset.pct_change().dropna()
    joined = pd.concat([mret, aret], axis=1, join="inner").dropna()
    if len(joined) < 20:
        return float("nan")
    cov  = joined.cov().iloc[0, 1]
    var  = joined.iloc[:, 0].var()
    beta = cov / var if var else float("nan")
    rm   = historical_return(market) / 100
    return (rf + beta * (rm - rf)) * 100


def ddm_return(ticker: str) -> float:
    """Gordon Growth Model: r = D1/P0 + g"""
    info   = yf.Ticker(ticker).info
    div    = info.get("dividendRate")
    price  = info.get("currentPrice") or info.get("regularMarketPrice")
    growth = info.get("earningsGrowth") or info.get("revenueGrowth", 0.03)
    if not div or not price or price == 0:
        return float("nan")
    return (div / price + growth) * 100
