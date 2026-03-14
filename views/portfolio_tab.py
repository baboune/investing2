import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


from data.fetcher import fetch_price_history, validate_ticker, HORIZON_MAP
from data.models import historical_return, capm_return, ddm_return
from db.database import (
    get_portfolio_tickers, add_portfolio_ticker, remove_portfolio_ticker,
)

METHOD_DESC = {
    "Historical Returns": (
        "Annualised geometric mean return over the selected horizon. "
        "**Assumption:** the past is a reliable guide to the future. "
        "Simple but backward-looking; sensitive to the chosen window."
    ),
    "CAPM": (
        "Capital Asset Pricing Model: E(R) = Rf + β × (Rm − Rf). "
        "**Assumptions:** markets are efficient, investors are rational, single-period horizon. "
        "Beta is estimated against SPY; Rf = current 10Y Treasury yield."
    ),
    "DDM (Gordon Growth)": (
        "Dividend Discount Model: r = D₁/P₀ + g. "
        "**Assumptions:** dividends grow at a constant rate g forever. "
        "Only meaningful for dividend-paying securities; uses trailing dividend and "
        "earnings-growth rate from yfinance."
    ),
}


def render_portfolio_tab():
    st.title("Portfolio Analysis")

    # ── Ticker management ──────────────────────────────────────────────────────
    st.subheader("Ticker Management")

    with st.form("add_portfolio_ticker"):
        new_ticker = st.text_input("Add ticker (e.g. AAPL, SPY, STO.ST)")
        submitted  = st.form_submit_button("Add")

    if submitted and new_ticker.strip():
        symbol = new_ticker.strip().upper()
        # noinspection PyTypeChecker
        with st.spinner(f"Validating {symbol}…"):
            if validate_ticker(symbol):
                add_portfolio_ticker(symbol)
                st.success(f"Added {symbol}")
                st.cache_data.clear()
            else:
                st.error(
                    f"**{symbol}** was not found on Yahoo Finance. "
                    "Check the symbol and try again (e.g. use `.ST` suffix for Stockholm, `.PA` for Paris)."
                )

    tickers = get_portfolio_tickers()

    if tickers:
        remove_col, _ = st.columns([1, 3])
        with remove_col:
            to_remove = st.selectbox("Remove ticker", ["—"] + tickers)
            if st.button("Remove") and to_remove != "—":
                remove_portfolio_ticker(to_remove)
                st.success(f"Removed {to_remove}")
                st.rerun()
    else:
        st.info("No tickers added yet.")
        return

    st.divider()

    # ── Time horizon ───────────────────────────────────────────────────────────
    st.subheader("Time Horizon")
    horizon = st.select_slider(
        "Select horizon", options=list(HORIZON_MAP.keys()), value="1y",
    )
    days = HORIZON_MAP[horizon]

    # ── Normalised price history ───────────────────────────────────────────────
    st.subheader("Normalised Price History")
    # noinspection PyTypeChecker
    with st.spinner("Fetching price data…"):
        price_data = {
            t: s for t in tickers
            if not (s := fetch_price_history(t, days)).empty
        }

    if price_data:
        fig = go.Figure()
        for t, s in price_data.items():
            normed = s / s.iloc[0] * 100
            fig.add_trace(go.Scatter(x=normed.index, y=normed.values, name=t))
        fig.update_layout(
            height=380, yaxis_title="Indexed (100 = start)",
            xaxis_title="Date", hovermode="x unified",
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig, width="stretch")

    # ── Covariance / correlation ───────────────────────────────────────────────
    st.subheader("Covariance & Correlation Matrix")
    if len(price_data) >= 2:
        returns = pd.DataFrame(
            {t: s.pct_change().dropna() for t, s in price_data.items()}
        ).dropna()

        corr_tab, cov_tab = st.tabs(["Correlation", "Covariance (annualised)"])
        with corr_tab:
            fig_c = px.imshow(
                returns.corr(), text_auto=".2f",
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto",
            )
            fig_c.update_layout(height=400)
            st.plotly_chart(fig_c, width="stretch")
        with cov_tab:
            fig_v = px.imshow(
                returns.cov() * 252, text_auto=".4f",
                color_continuous_scale="Blues", aspect="auto",
            )
            fig_v.update_layout(height=400)
            st.plotly_chart(fig_v, width="stretch")
    else:
        st.info("Add at least 2 tickers to compute the covariance matrix.")

    # ── Expected returns ───────────────────────────────────────────────────────
    st.subheader("Expected Returns")
    method = st.radio("Estimation method", list(METHOD_DESC.keys()), horizontal=True)
    st.caption(METHOD_DESC[method])

    results = {}
    # noinspection PyTypeChecker
    with st.spinner("Computing expected returns…"):
        for t in tickers:
            if t not in price_data:
                results[t] = float("nan")
            elif method == "Historical Returns":
                results[t] = historical_return(price_data[t])
            elif method == "CAPM":
                results[t] = capm_return(t, days)
            else:
                results[t] = ddm_return(t)

    ret_df = (
        pd.DataFrame({"Ticker": results.keys(), "Expected Annual Return (%)": results.values()})
        .set_index("Ticker")
        .round(2)
    )

    col_a, col_b = st.columns([1, 2])
    with col_a:
        st.dataframe(ret_df, width="stretch")
    with col_b:
        valid = ret_df.dropna()
        if not valid.empty:
            fig_r = px.bar(
                valid.reset_index(), x="Ticker", y="Expected Annual Return (%)",
                color="Expected Annual Return (%)",
                color_continuous_scale=["#ef553b", "#ffa15a", "#00cc96"],
            )
            fig_r.update_layout(height=320, showlegend=False)
            st.plotly_chart(fig_r, width="stretch")
