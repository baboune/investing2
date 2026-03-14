import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

from data.fetcher import fetch_indicator
from data.models import compute_fed_model

INDICATORS = {
    "OMX Stockholm 30":        "^OMX",
    "Nasdaq Composite":        "^IXIC",
    "S&P 500":                 "^GSPC",
    "10Y US Treasury Yield (%)": "^TNX",
}

PERIOD_OPTIONS = {
    "1W": "5d", "1M": "1mo", "3M": "3mo", "6M": "6mo",
    "1Y": "1y", "3Y": "3y", "5Y": "5y", "10Y": "10y", "Max": "max",
}


def _sparkline(hist: pd.Series, name: str) -> go.Figure:
    is_down    = hist.iloc[-1] < hist.iloc[0]
    line_color = "rgba(239,85,59,1)"  if is_down else "rgba(0,204,150,1)"
    fill_color = "rgba(239,85,59,0.08)" if is_down else "rgba(0,204,150,0.08)"
    is_yield   = "Yield" in name
    fmt        = (lambda v: f"{v:.2f}%") if is_yield else (lambda v: f"{v:,.2f}")
    v_start, v_end = hist.iloc[0], hist.iloc[-1]

    fig = go.Figure(go.Scatter(
        x=hist.index, y=hist.values,
        mode="lines", line=dict(color=line_color, width=1.5),
        fill="tozeroy", fillcolor=fill_color,
        hovertemplate="%{x|%b %d, %Y}<br><b>%{y:.2f}</b><extra></extra>",
    ))
    fig.add_annotation(
        x=hist.index[0], y=v_start, text=fmt(v_start), showarrow=False,
        xanchor="left", yanchor="bottom", font=dict(size=10, color=line_color),
    )
    fig.add_annotation(
        x=hist.index[-1], y=v_end, text=fmt(v_end), showarrow=False,
        xanchor="right", yanchor="bottom", font=dict(size=10, color=line_color),
    )
    fig.update_layout(
        height=180,
        margin=dict(l=4, r=4, t=4, b=24),
        xaxis=dict(
            showgrid=False, zeroline=False,
            tickformat="%b %Y", tickmode="array",
            tickvals=[hist.index[0], hist.index[-1]],
            ticktext=[hist.index[0].strftime("%b %Y"), hist.index[-1].strftime("%b %Y")],
            tickfont=dict(size=9), tickcolor="gray",
        ),
        yaxis=dict(
            visible=True, fixedrange=True,
            showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False,
            tickfont=dict(size=9), tickformat=".2f", nticks=4,
        ),
        showlegend=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_main_tab():
    st.title("Global Market Overview")

    # ── Metric cards ───────────────────────────────────────────────────────────
    cols = st.columns(len(INDICATORS))
    for col, (name, ticker) in zip(cols, INDICATORS.items()):
        with col:
            # noinspection PyTypeChecker
            with st.spinner(f"Loading {name}…"):
                data = fetch_indicator(ticker)
            is_yield    = "Yield" in name
            label       = f"{data['price']:.2f}%" if is_yield else f"{data['price']:,.2f}"
            delta_label = f"{data['chg']:+.2f}%"
            st.metric(label=name, value=label, delta=delta_label)

    # ── Sparklines ─────────────────────────────────────────────────────────────
    period_label = st.selectbox(
        "Chart period", options=list(PERIOD_OPTIONS.keys()), index=4,
        key="indicator_period",
    )
    yf_period = PERIOD_OPTIONS[period_label]

    cols2 = st.columns(len(INDICATORS))
    for col, (name, ticker) in zip(cols2, INDICATORS.items()):
        with col:
            hist = yf.Ticker(ticker).history(period=yf_period)["Close"]
            if not hist.empty:
                hist.index = pd.to_datetime(hist.index).tz_localize(None)
                st.plotly_chart(
                    _sparkline(hist, name),
                    width="stretch",
                    config={"displayModeBar": False},
                )
            else:
                st.caption("No data")

    st.divider()

    # ── Fed Model ──────────────────────────────────────────────────────────────
    st.subheader("Fed Model")
    st.markdown(
        """
        The **Fed Model** compares the **earnings yield** of the S&P 500 (= 1 / Trailing P/E)
        with the **10-year US Treasury yield**.
        - **Spread > 0** → equities are *undervalued* relative to bonds (buy stocks).
        - **Spread < 0** → bonds offer a better risk-adjusted return (buy bonds).

        *Note: This is a simplified model. The earnings yield series is approximated from
        SPY's trailing P/E and scaled by historical price movements.*
        """
    )

    # noinspection PyTypeChecker
    with st.spinner("Computing Fed Model…"):
        try:
            fed_df, ey_latest, _ = compute_fed_model()

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=fed_df.index, y=fed_df["earnings_yield"],
                name="S&P 500 Earnings Yield (%)", line=dict(color="#00cc96"),
            ))
            fig.add_trace(go.Scatter(
                x=fed_df.index, y=fed_df["treasury_yield"],
                name="10Y Treasury Yield (%)", line=dict(color="#ef553b"),
            ))
            fig.add_trace(go.Scatter(
                x=fed_df.index, y=fed_df["spread"],
                name="Spread (EY − TY)", line=dict(color="#636efa", dash="dot"),
                fill="tozeroy", fillcolor="rgba(99,110,250,0.08)",
            ))
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            fig.update_layout(
                height=420,
                legend=dict(orientation="h", y=-0.15),
                xaxis_title="Date", yaxis_title="Yield (%)",
                hovermode="x unified",
            )
            st.plotly_chart(fig, width="stretch")

            spread_now = fed_df["spread"].iloc[-1]
            sentiment  = "📈 Equities appear **undervalued** vs bonds" if spread_now > 0 \
                         else "📉 Bonds appear **more attractive** than equities"
            st.info(f"Current spread: **{spread_now:.2f}%** — {sentiment}")

        except Exception as e:
            st.error(f"Could not compute Fed Model: {e}")
