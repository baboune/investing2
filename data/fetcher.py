import streamlit as st
import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

from db.database import cache_prices

HORIZON_MAP = {
    "3m":  90,
    "1y":  365,
    "3y":  1095,
    "5y":  1825,
    "10y": 3650,
}


@st.cache_data(ttl=300)
def fetch_price_history(ticker: str, days: int) -> pd.Series:
    end   = datetime.today()
    start = end - timedelta(days=days)
    df    = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        return pd.Series(dtype=float)
    series = df["Close"].squeeze()
    cache_prices(ticker, series)
    return series


@st.cache_data(ttl=300)
def fetch_current_price(ticker: str) -> float:
    try:
        hist = yf.Ticker(ticker).history(period="5d")
        if not hist.empty:
            return float(hist["Close"].iloc[-1])
    except Exception:
        pass
    return float("nan")


def validate_ticker(ticker: str) -> bool:
    """Return True if the ticker resolves to a tradeable instrument on Yahoo Finance."""
    try:
        hist = yf.Ticker(ticker).history(period="5d")
        return not hist.empty
    except Exception:
        return False


@st.cache_data(ttl=300)
def fetch_indicator(ticker: str) -> dict:
    hist  = yf.Ticker(ticker).history(period="2d")
    price = hist["Close"].iloc[-1] if not hist.empty else float("nan")
    prev  = hist["Close"].iloc[-2] if len(hist) > 1 else price
    chg   = ((price - prev) / prev * 100) if prev else 0.0
    return {"price": price, "chg": chg}
