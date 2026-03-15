import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go

from data.fetcher import fetch_indicator
from plotly.subplots import make_subplots
from data.models import compute_fed_model, compute_cape_vs_rates, compute_consumer_confidence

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

    st.divider()

    # ── CAPE vs Interest Rates ────────────────────────────────────────────────
    st.subheader("Valuation vs Interest Rates (CAPE)")
    st.markdown(
        """
        The **CAPE ratio** (Cyclically Adjusted Price-Earnings, or Shiller P/E)
        measures how expensive the stock market is relative to long-term earnings.
        Plotting it against **long-term interest rates** reveals a well-known
        inverse relationship: when rates rise, valuations tend to compress; when
        rates fall, valuations tend to expand.

        *Note: True CAPE uses 10-year inflation-adjusted earnings. This chart
        approximates CAPE by scaling SPY's current trailing P/E proportionally
        with S&P 500 price changes over the available ~10-year window.*
        """
    )

    # noinspection PyTypeChecker
    with st.spinner("Computing CAPE vs rates\u2026"):
        try:
            cape_df, cape_now, cape_avg, tnx_avg = compute_cape_vs_rates()
            tnx_now = cape_df["treasury_yield"].iloc[-1]

            fig_cape = make_subplots(specs=[[{"secondary_y": True}]])

            fig_cape.add_trace(
                go.Scatter(
                    x=cape_df.index, y=cape_df["cape"],
                    name="CAPE (P/E)", line=dict(color="#636efa", width=2),
                ),
                secondary_y=False,
            )
            fig_cape.add_trace(
                go.Scatter(
                    x=cape_df.index, y=cape_df["treasury_yield"],
                    name="10Y Treasury Yield (%)",
                    line=dict(color="#ef553b", width=2),
                ),
                secondary_y=True,
            )

            # Long-term average lines
            fig_cape.add_hline(
                y=cape_avg, line_dash="dot", line_color="rgba(99,110,250,0.4)",
                annotation_text=f"Avg CAPE {cape_avg:.1f}",
                annotation_position="top left",
                secondary_y=False,
            )

            fig_cape.update_layout(
                height=440,
                legend=dict(orientation="h", y=-0.12),
                hovermode="x unified",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            fig_cape.update_yaxes(
                title_text="CAPE (P/E Ratio)", secondary_y=False,
                showgrid=True, gridcolor="rgba(128,128,128,0.1)",
                title_font=dict(color="#636efa"),
                tickfont=dict(color="#636efa"),
            )
            fig_cape.update_yaxes(
                title_text="10Y Treasury Yield (%)", secondary_y=True,
                showgrid=False,
                title_font=dict(color="#ef553b"),
                tickfont=dict(color="#ef553b"),
            )
            fig_cape.update_xaxes(
                showgrid=True, gridcolor="rgba(128,128,128,0.1)",
            )

            st.plotly_chart(fig_cape, width="stretch")

            # ── Current situation analysis ────────────────────────────────────
            cape_vs_avg = ((cape_now - cape_avg) / cape_avg) * 100

            if cape_now > cape_avg * 1.2:
                valuation = "significantly **above**"
                valuation_tone = "warning"
            elif cape_now > cape_avg:
                valuation = "**above**"
                valuation_tone = "info"
            elif cape_now < cape_avg * 0.8:
                valuation = "significantly **below**"
                valuation_tone = "success"
            else:
                valuation = "**below**"
                valuation_tone = "info"

            if tnx_now > tnx_avg:
                rate_context = (
                    f"Meanwhile, the 10-year Treasury yield sits at **{tnx_now:.2f}%**, "
                    f"above its {len(cape_df) // 12}-year average of {tnx_avg:.2f}%. "
                    f"Elevated rates increase the discount rate applied to future earnings "
                    f"and make bonds a more competitive alternative to equities."
                )
            else:
                rate_context = (
                    f"Meanwhile, the 10-year Treasury yield sits at **{tnx_now:.2f}%**, "
                    f"below its {len(cape_df) // 12}-year average of {tnx_avg:.2f}%. "
                    f"Low rates support higher equity valuations by reducing the discount "
                    f"rate on future earnings and making bonds less attractive."
                )

            if cape_now > cape_avg and tnx_now > tnx_avg:
                outlook = (
                    "**Interpretation:** Valuations are stretched while rates are elevated "
                    "\u2014 a historically unfavourable combination. When rates are high, "
                    "high multiples are harder to sustain. This environment has often preceded "
                    "periods of below-average equity returns. Investors may want to favour "
                    "quality, shorter-duration assets and maintain ample liquidity."
                )
            elif cape_now > cape_avg and tnx_now <= tnx_avg:
                outlook = (
                    "**Interpretation:** Valuations are above average, but low interest rates "
                    "provide some justification (lower discount rates support higher multiples). "
                    "This is the \u201cThere Is No Alternative\u201d (TINA) environment. "
                    "Equities may continue to perform, but any sharp rate increase could trigger "
                    "a repricing."
                )
            elif cape_now <= cape_avg and tnx_now > tnx_avg:
                outlook = (
                    "**Interpretation:** Valuations are below their historical average while "
                    "rates are elevated. If rates decline from here, equities could benefit "
                    "from both multiple expansion and improved earnings growth expectations. "
                    "This setup has historically been constructive for forward returns."
                )
            else:
                outlook = (
                    "**Interpretation:** Both valuations and rates are below their historical "
                    "averages. This is typically a favourable entry point for long-term equity "
                    "investors, as low multiples combined with accommodative monetary policy "
                    "have historically preceded above-average returns."
                )

            analysis = (
                f"The current CAPE stands at **{cape_now:.1f}**, which is {valuation} "
                f"its {len(cape_df) // 12}-year average of {cape_avg:.1f} "
                f"({cape_vs_avg:+.0f}%).\n\n"
                f"{rate_context}\n\n"
                f"{outlook}"
            )

            getattr(st, valuation_tone)(analysis)

        except Exception as e:
            st.error(f"Could not compute CAPE vs rates: {e}")

    st.divider()

    # ── Consumer Confidence vs Spending ───────────────────────────────────────
    st.subheader("Consumer Confidence & Spending (Recession Indicator)")
    st.markdown(
        """
        Year-over-year changes in **consumer confidence** (University of Michigan
        Sentiment Index) and **consumer spending** (Personal Consumption
        Expenditures) have historically been reliable recession signals.
        When consumer confidence falls **below \u221220% YOY**, it has preceded
        or coincided with every US recession since 1970. The shaded areas below
        highlight these danger zones.
        """
    )

    # noinspection PyTypeChecker
    with st.spinner("Fetching consumer data from FRED\u2026"):
        try:
            cc_df = compute_consumer_confidence()

            fig_cc = make_subplots(specs=[[{"secondary_y": True}]])

            # Spending (red, left axis)
            fig_cc.add_trace(
                go.Scatter(
                    x=cc_df.index, y=cc_df["spending_yoy"],
                    name="US Consumer Spending % YOY",
                    line=dict(color="#ef553b", width=2.5),
                ),
                secondary_y=False,
            )

            # Consumer confidence (dark blue, right axis)
            fig_cc.add_trace(
                go.Scatter(
                    x=cc_df.index, y=cc_df["confidence_yoy"],
                    name="Consumer Confidence % YOY",
                    line=dict(color="#1a1a6e", width=1.5),
                ),
                secondary_y=True,
            )

            # Dashed line at -20 on the right axis
            fig_cc.add_hline(
                y=-20, line_dash="dash", line_color="#1a1a6e", line_width=2,
                annotation_text="Recession trigger (\u221220%)",
                annotation_position="bottom left",
                annotation_font_color="#1a1a6e",
                secondary_y=True,
            )

            # Shade periods where confidence YOY <= -20
            conf = cc_df["confidence_yoy"]
            below = conf <= -20
            in_zone = False
            zone_start = None
            for dt, is_below in below.items():
                if is_below and not in_zone:
                    zone_start = dt
                    in_zone = True
                elif not is_below and in_zone:
                    fig_cc.add_vrect(
                        x0=zone_start, x1=dt,
                        fillcolor="rgba(180,160,220,0.25)",
                        line_width=0, layer="below",
                    )
                    in_zone = False
            # Close any open zone at the end
            if in_zone:
                fig_cc.add_vrect(
                    x0=zone_start, x1=cc_df.index[-1],
                    fillcolor="rgba(180,160,220,0.25)",
                    line_width=0, layer="below",
                )

            fig_cc.update_layout(
                height=460,
                legend=dict(orientation="h", y=-0.12),
                hovermode="x unified",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
            )
            fig_cc.update_yaxes(
                title_text="Consumer Spending % YOY", secondary_y=False,
                showgrid=True, gridcolor="rgba(128,128,128,0.1)",
                title_font=dict(color="#ef553b"),
                tickfont=dict(color="#ef553b"),
            )
            fig_cc.update_yaxes(
                title_text="Consumer Confidence % YOY", secondary_y=True,
                showgrid=False,
                title_font=dict(color="#1a1a6e"),
                tickfont=dict(color="#1a1a6e"),
            )
            fig_cc.update_xaxes(
                showgrid=True, gridcolor="rgba(128,128,128,0.1)",
            )

            st.plotly_chart(fig_cc, width="stretch")

            # ── Current situation ─────────────────────────────────────────────
            conf_now = conf.iloc[-1]
            spend_now = cc_df["spending_yoy"].iloc[-1]
            conf_date = conf.index[-1].strftime("%B %Y")

            if conf_now <= -20:
                tone = "error"
                situation = (
                    f"As of **{conf_date}**, consumer confidence YOY change is "
                    f"**{conf_now:.1f}%**, which is **at or below the \u221220% "
                    f"recession trigger**. Historically, every time this threshold "
                    f"has been breached, the US economy was either entering or "
                    f"already in a recession. Consumer spending growth stands at "
                    f"**{spend_now:.1f}% YOY** \u2014 "
                    + ("which is also weakening, reinforcing the recessionary signal."
                       if spend_now < 2 else
                       "which remains positive for now, but confidence typically "
                       "leads spending by several months.")
                )
            elif conf_now <= -10:
                tone = "warning"
                situation = (
                    f"As of **{conf_date}**, consumer confidence YOY change is "
                    f"**{conf_now:.1f}%**, approaching the \u221220% recession "
                    f"trigger level. While not yet in the danger zone, the trend "
                    f"warrants close monitoring. Consumer spending growth is at "
                    f"**{spend_now:.1f}% YOY**. A continued deterioration in "
                    f"confidence could signal an upcoming slowdown."
                )
            elif conf_now < 0:
                tone = "info"
                situation = (
                    f"As of **{conf_date}**, consumer confidence YOY change is "
                    f"**{conf_now:.1f}%** \u2014 negative but well above the "
                    f"\u221220% recession threshold. Consumer spending growth is "
                    f"at **{spend_now:.1f}% YOY**. Sentiment is softening but "
                    f"not yet at levels historically associated with recessions."
                )
            else:
                tone = "success"
                situation = (
                    f"As of **{conf_date}**, consumer confidence YOY change is "
                    f"**{conf_now:+.1f}%**, firmly in positive territory and well "
                    f"above the \u221220% recession trigger. Consumer spending "
                    f"growth is at **{spend_now:.1f}% YOY**. There is currently "
                    f"no recession signal from this indicator."
                )

            getattr(st, tone)(situation)

        except Exception as e:
            st.error(f"Could not fetch consumer confidence data: {e}")
