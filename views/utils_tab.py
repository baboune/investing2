import streamlit as st
import yfinance as yf
import pandas as pd


@st.cache_data(ttl=600)
def _search_tickers(query: str) -> list[dict]:
    """Search Yahoo Finance for tickers matching the query string."""
    try:
        results = yf.Search(query)
        quotes = results.quotes if hasattr(results, "quotes") else []
        return [
            {
                "Symbol": q.get("symbol", ""),
                "Name": q.get("shortname") or q.get("longname", ""),
                "Type": q.get("quoteType", ""),
                "Exchange": q.get("exchange", ""),
            }
            for q in quotes
            if q.get("symbol")
        ]
    except Exception:
        return []


def render_utils_tab():
    st.title("Utilities")

    # ── Ticker Search ─────────────────────────────────────────────────────────
    st.subheader("Ticker Lookup")
    st.markdown(
        "Search for a stock, ETF, or fund by name to find its Yahoo Finance symbol."
    )

    query = st.text_input(
        "Search", placeholder="e.g. Verallia, Vanguard S&P 500, Tesla",
        key="ticker_search_input",
    )

    if query.strip():
        # noinspection PyTypeChecker
        with st.spinner("Searching\u2026"):
            results = _search_tickers(query.strip())

        if results:
            st.dataframe(
                pd.DataFrame(results),
                width="stretch",
                hide_index=True,
            )
        else:
            st.warning(f"No results found for \u201c{query}\u201d.")
