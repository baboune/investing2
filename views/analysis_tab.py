import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import date

from data.fetcher import validate_ticker

# ── Constants ──────────────────────────────────────────────────────────────────

PERIODS = ["1D", "5D", "1M", "YTD", "1Y", "5Y", "Max"]

PERIOD_CONFIG = {
    "1D":  {"period": "1d",  "interval": "5m",  "sma_ok": False},
    "5D":  {"period": "5d",  "interval": "30m", "sma_ok": False},
    "1M":  {"period": "1mo", "interval": "1d",  "sma_ok": True},
    "YTD": {"period": None,  "interval": "1d",  "sma_ok": True},
    "1Y":  {"period": "1y",  "interval": "1d",  "sma_ok": True},
    "5Y":  {"period": "5y",  "interval": "1wk", "sma_ok": True},
    "Max": {"period": "max", "interval": "1wk", "sma_ok": True},
}

SMA_WINDOWS = {"1W (5d)": 5, "3M (63d)": 63, "1Y (252d)": 252}
SMA_COLORS = {"1W (5d)": "#ffa15a", "3M (63d)": "#ab63fa", "1Y (252d)": "#19d3f3"}


# ── Data fetching ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=300)
def _fetch_history(ticker: str, period_label: str) -> pd.DataFrame:
    cfg = PERIOD_CONFIG[period_label]
    t = yf.Ticker(ticker)
    if period_label == "YTD":
        start = date(date.today().year, 1, 1)
        df = t.history(start=str(start), interval=cfg["interval"])
    else:
        df = t.history(period=cfg["period"], interval=cfg["interval"])
    if not df.empty:
        df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


# ── Technical indicators ───────────────────────────────────────────────────────

def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = (-delta.clip(upper=0)).rolling(window).mean()
    rs = gain / loss
    return 100 - 100 / (1 + rs)


def _compute_macd(close: pd.Series):
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    histogram = macd - signal
    return macd, signal, histogram


# ── Analysis helpers ───────────────────────────────────────────────────────────

def _rsi_analysis(rsi: pd.Series) -> tuple[str, str, str]:
    """Returns (label, st_method_name, recommendation)."""
    last = rsi.dropna().iloc[-1]
    if last >= 70:
        return (
            f"Overbought ({last:.1f})", "error",
            "RSI is above 70, indicating the asset may be overbought. "
            "Consider waiting for a pullback before adding to your position.",
        )
    if last >= 60:
        return (
            f"Approaching overbought ({last:.1f})", "warning",
            "RSI is in the 60\u201370 range. Momentum is positive but nearing "
            "overbought territory. Monitor for a potential reversal.",
        )
    if last <= 30:
        return (
            f"Oversold ({last:.1f})", "success",
            "RSI is below 30, signalling a potentially oversold condition. "
            "This may represent a buying opportunity \u2014 confirm with other indicators.",
        )
    if last <= 40:
        return (
            f"Approaching oversold ({last:.1f})", "warning",
            "RSI is in the 30\u201340 range. Momentum is weak and the asset is "
            "approaching oversold levels. Watch for stabilisation.",
        )
    return (
        f"Neutral ({last:.1f})", "info",
        "RSI is in neutral territory (40\u201360), indicating no clear "
        "directional signal from momentum.",
    )


def _macd_analysis(macd: pd.Series, signal: pd.Series, histogram: pd.Series) -> tuple[str, str, str]:
    """Returns (trend_label, st_method_name, recommendation)."""
    h = histogram.dropna()
    last_h = h.iloc[-1]
    prev_h = h.iloc[-2] if len(h) > 1 else last_h

    # Detect crossover in the last 3 bars
    recent = h.tail(3)
    crossover = any(recent.iloc[i - 1] * recent.iloc[i] < 0 for i in range(1, len(recent)))

    if last_h >= 0:
        trend = "Bullish"
        st_method = "success"
        if crossover:
            rec = (
                "A recent **bullish crossover** was detected \u2014 MACD crossed above "
                "the signal line, suggesting building upward momentum."
            )
        elif last_h > prev_h:
            rec = (
                "MACD is above the signal line with an **expanding histogram**, "
                "indicating strengthening bullish momentum."
            )
        else:
            rec = (
                "MACD is above the signal line but the histogram is **contracting**, "
                "suggesting bullish momentum may be fading."
            )
    else:
        trend = "Bearish"
        st_method = "error"
        if crossover:
            rec = (
                "A recent **bearish crossover** was detected \u2014 MACD crossed below "
                "the signal line, suggesting building downward momentum. "
                "Consider reducing exposure."
            )
        elif last_h < prev_h:
            rec = (
                "MACD is below the signal line with an **expanding negative histogram**, "
                "indicating strengthening bearish momentum."
            )
        else:
            rec = (
                "MACD is below the signal line but the histogram is **contracting**, "
                "suggesting bearish momentum may be weakening."
            )

    return trend, st_method, rec


# ── Price action & SMA analysis ────────────────────────────────────────────────

def _price_action_analysis(close: pd.Series, df: pd.DataFrame) -> str:
    """Analyse recent price action: trend, volatility, support/resistance."""
    last = close.iloc[-1]
    n = len(close)

    # Recent returns
    chg_5 = ((last / close.iloc[-min(5, n)]) - 1) * 100 if n >= 2 else 0
    chg_20 = ((last / close.iloc[-min(20, n)]) - 1) * 100 if n >= 2 else 0

    # 20-period high / low
    window = min(20, n)
    high_20 = close.tail(window).max()
    low_20 = close.tail(window).min()
    pct_from_high = ((last - high_20) / high_20) * 100
    pct_from_low = ((last - low_20) / low_20) * 100

    # Volatility (annualised standard deviation of daily returns)
    returns = close.pct_change().dropna()
    vol = returns.tail(min(20, len(returns))).std() * (252 ** 0.5) * 100 if len(returns) > 1 else 0

    # Trend direction via simple slope
    if chg_20 > 5:
        trend = "uptrend"
        trend_desc = f"The price has gained **{chg_20:+.1f}%** over the last 20 periods, indicating a clear **uptrend**."
    elif chg_20 < -5:
        trend = "downtrend"
        trend_desc = f"The price has declined **{chg_20:+.1f}%** over the last 20 periods, indicating a **downtrend**."
    else:
        trend = "sideways"
        trend_desc = f"The price has moved **{chg_20:+.1f}%** over the last 20 periods, suggesting a **sideways / consolidation** phase."

    # Volume trend
    vol_series = df["Volume"].tail(min(20, len(df)))
    avg_vol = vol_series.mean()
    recent_vol = df["Volume"].tail(min(5, len(df))).mean()
    if avg_vol > 0:
        vol_ratio = recent_vol / avg_vol
        if vol_ratio > 1.5:
            vol_desc = f"Recent volume is **{vol_ratio:.1f}x the 20-period average**, signalling heightened interest. High volume during a {trend} strengthens the conviction of the move."
        elif vol_ratio < 0.6:
            vol_desc = f"Recent volume is **{vol_ratio:.1f}x the 20-period average**, indicating low participation. Low volume moves are less reliable and more prone to reversals."
        else:
            vol_desc = f"Volume is roughly in line with the 20-period average ({vol_ratio:.1f}x), suggesting normal market participation."
    else:
        vol_desc = "Volume data is unavailable."

    lines = [
        f"**Current price:** {last:,.2f}",
        "",
        f"**Short-term performance:** {chg_5:+.1f}% (5 periods) | {chg_20:+.1f}% (20 periods)",
        "",
        trend_desc,
        "",
        f"The price is **{pct_from_high:+.1f}%** from its 20-period high ({high_20:,.2f}) "
        f"and **{pct_from_low:+.1f}%** from its 20-period low ({low_20:,.2f}).",
        "",
        f"**Annualised volatility** (20-period): **{vol:.1f}%**. "
        + ("This is relatively high \u2014 expect wider price swings and consider sizing positions accordingly."
           if vol > 40 else
           "This is moderate \u2014 typical for liquid equities."
           if vol > 20 else
           "This is relatively low \u2014 the price has been stable."),
        "",
        f"**Volume:** {vol_desc}",
    ]
    return "\n".join(lines)


def _sma_analysis(close: pd.Series, sma_enabled: dict) -> str:
    """Analyse moving average crossovers and price position relative to SMAs."""
    last = close.iloc[-1]
    sections = []

    active_smas = {}
    for label, window in SMA_WINDOWS.items():
        if sma_enabled.get(label) and len(close) >= window:
            active_smas[label] = close.rolling(window).mean().iloc[-1]

    if not active_smas:
        return "*Moving averages are disabled or insufficient data is available for the selected period.*"

    # Price vs each SMA
    for label, sma_val in active_smas.items():
        pct_diff = ((last - sma_val) / sma_val) * 100
        position = "above" if last > sma_val else "below"
        sections.append(
            f"- **SMA {label}** = {sma_val:,.2f} \u2014 price is **{position}** "
            f"by {abs(pct_diff):.1f}%. "
            + (f"Trading above this average is generally a **bullish** signal."
               if position == "above" else
               f"Trading below this average is generally a **bearish** signal.")
        )

    # Golden / death cross detection (short-term SMA vs long-term SMA)
    sma_keys = list(active_smas.keys())
    if len(sma_keys) >= 2:
        short_label, long_label = sma_keys[0], sma_keys[-1]
        short_val, long_val = active_smas[short_label], active_smas[long_label]
        if short_val > long_val:
            sections.append(
                f"\nThe short-term SMA ({short_label}) is **above** the long-term SMA ({long_label}), "
                f"which is a **bullish alignment** (similar to a golden cross pattern). "
                f"This suggests the recent trend is outperforming the longer-term average."
            )
        else:
            sections.append(
                f"\nThe short-term SMA ({short_label}) is **below** the long-term SMA ({long_label}), "
                f"which is a **bearish alignment** (similar to a death cross pattern). "
                f"This suggests the recent trend is underperforming the longer-term average."
            )

    return "\n".join(sections)


def _overall_recommendation(
    close: pd.Series, rsi_label: str, macd_trend: str, sma_enabled: dict
) -> str:
    """Synthesise all indicators into an overall trading recommendation."""
    last = close.iloc[-1]
    n = len(close)

    # Score: +1 bullish, -1 bearish per signal
    signals = []
    score = 0

    # RSI
    rsi_lower = rsi_label.lower()
    if "overbought" in rsi_lower:
        signals.append(("RSI", "Bearish", "overbought \u2014 potential downside"))
        score -= 1
    elif "oversold" in rsi_lower:
        signals.append(("RSI", "Bullish", "oversold \u2014 potential upside"))
        score += 1
    elif "approaching overbought" in rsi_lower:
        signals.append(("RSI", "Slightly bearish", "approaching overbought"))
        score -= 0.5
    elif "approaching oversold" in rsi_lower:
        signals.append(("RSI", "Slightly bullish", "approaching oversold"))
        score += 0.5
    else:
        signals.append(("RSI", "Neutral", "no directional signal"))

    # MACD
    if macd_trend == "Bullish":
        signals.append(("MACD", "Bullish", "positive momentum"))
        score += 1
    else:
        signals.append(("MACD", "Bearish", "negative momentum"))
        score -= 1

    # Trend (20-period return)
    chg_20 = ((last / close.iloc[-min(20, n)]) - 1) * 100 if n >= 2 else 0
    if chg_20 > 5:
        signals.append(("Price trend", "Bullish", f"{chg_20:+.1f}% over 20 periods"))
        score += 1
    elif chg_20 < -5:
        signals.append(("Price trend", "Bearish", f"{chg_20:+.1f}% over 20 periods"))
        score -= 1
    else:
        signals.append(("Price trend", "Neutral", f"{chg_20:+.1f}% over 20 periods"))

    # SMA alignment
    active_smas = {}
    for label, window in SMA_WINDOWS.items():
        if sma_enabled.get(label) and len(close) >= window:
            active_smas[label] = close.rolling(window).mean().iloc[-1]

    if active_smas:
        above_count = sum(1 for v in active_smas.values() if last > v)
        total = len(active_smas)
        if above_count == total:
            signals.append(("SMAs", "Bullish", f"price above all {total} moving averages"))
            score += 1
        elif above_count == 0:
            signals.append(("SMAs", "Bearish", f"price below all {total} moving averages"))
            score -= 1
        else:
            signals.append(("SMAs", "Mixed", f"price above {above_count}/{total} moving averages"))

    # Build signal table
    table_lines = ["| Indicator | Signal | Detail |", "|---|---|---|"]
    for name, sig, detail in signals:
        table_lines.append(f"| {name} | **{sig}** | {detail} |")
    table = "\n".join(table_lines)

    # Overall verdict
    if score >= 2:
        verdict = "Bullish"
        colour = "success"
        guidance = (
            "The majority of indicators are aligned bullish. This setup favours **long positions**.\n\n"
            "**Possible strategy:**\n"
            "- **Entry:** Consider buying at the current level or on a minor pullback to the nearest SMA support.\n"
            "- **Stop-loss:** Place a stop below the most recent swing low or the nearest SMA below the current price to limit downside.\n"
            "- **Take-profit:** Target the next resistance level (e.g. recent 20-period high) or trail your stop using the short-term SMA.\n"
            "- **Position sizing:** With bullish alignment, a standard position size is appropriate. "
            "If volatility is high, consider reducing size to manage risk."
        )
    elif score <= -2:
        verdict = "Bearish"
        colour = "error"
        guidance = (
            "The majority of indicators are aligned bearish. This setup favours **caution or short positions**.\n\n"
            "**Possible strategy:**\n"
            "- **If holding a long position:** Consider trimming or exiting, especially if the price breaks below key SMA support.\n"
            "- **If considering a short:** Enter on a bounce to the nearest SMA resistance with a stop above the recent swing high.\n"
            "- **If on the sidelines:** Wait for a clear reversal signal (e.g. RSI moving back above 30, or a bullish MACD crossover) before entering long.\n"
            "- **Risk management:** Bearish conditions can accelerate \u2014 use tight stops and avoid averaging down."
        )
    elif score > 0:
        verdict = "Slightly Bullish"
        colour = "info"
        guidance = (
            "Indicators lean slightly bullish but are not strongly aligned. Proceed with **moderate conviction**.\n\n"
            "**Possible strategy:**\n"
            "- **Entry:** Consider a small position with a plan to add if signals strengthen (e.g. MACD crossover, price clearing SMA resistance).\n"
            "- **Stop-loss:** Keep stops relatively tight since conviction is not high.\n"
            "- **Patience:** Watch for confirmation from additional indicators before committing a full position.\n"
            "- **Alternative:** Use a range-trading approach \u2014 buy near support, sell near resistance."
        )
    elif score < 0:
        verdict = "Slightly Bearish"
        colour = "warning"
        guidance = (
            "Indicators lean slightly bearish but are not strongly aligned. Exercise **caution**.\n\n"
            "**Possible strategy:**\n"
            "- **If holding:** Tighten stops and watch for a break below the nearest SMA support as a signal to reduce exposure.\n"
            "- **If entering:** Wait for clearer bearish confirmation before shorting, or for a reversal signal before going long.\n"
            "- **Hedging:** Consider protective puts or reducing allocation to manage downside risk while maintaining upside exposure.\n"
            "- **Key level to watch:** The nearest SMA \u2014 a decisive break below would turn the outlook more bearish."
        )
    else:
        verdict = "Neutral"
        colour = "info"
        guidance = (
            "Indicators are mixed with no clear directional bias. The market is likely in **consolidation**.\n\n"
            "**Possible strategy:**\n"
            "- **Range-trade:** Identify the recent trading range and buy near support, sell near resistance.\n"
            "- **Wait for breakout:** A decisive move above resistance or below support, accompanied by high volume, would signal the next directional move.\n"
            "- **Avoid overcommitting:** With no clear edge, keep position sizes small or stay on the sidelines.\n"
            "- **Monitor:** Watch for RSI divergence or MACD crossovers as early signals of the next trend."
        )

    return table, verdict, colour, guidance


def _render_detailed_analysis(
    *, ticker, close, df, rsi, rsi_label,
    macd_line, macd_signal, macd_hist, macd_trend, sma_enabled,
):
    """Render the full detailed analysis section."""

    # ── Price Action ──────────────────────────────────────────────────────────
    with st.expander("Price Action & Volume Analysis", expanded=True):
        st.markdown(_price_action_analysis(close, df))

    # ── Moving Averages ───────────────────────────────────────────────────────
    with st.expander("Moving Average Analysis", expanded=True):
        st.markdown(_sma_analysis(close, sma_enabled))

    # ── RSI Deep Dive ─────────────────────────────────────────────────────────
    with st.expander("RSI \u2014 Detailed Interpretation", expanded=True):
        last_rsi = rsi.dropna().iloc[-1]

        # Divergence detection
        price_higher = close.iloc[-1] > close.iloc[-min(20, len(close))]
        rsi_higher = last_rsi > rsi.dropna().iloc[-min(20, len(rsi.dropna()))]

        divergence = ""
        if price_higher and not rsi_higher:
            divergence = (
                "\n\n**Bearish divergence detected:** Price has made a higher high while "
                "RSI has made a lower high. This is a classic warning that the uptrend "
                "may be losing steam. Bearish divergences often precede pullbacks or trend reversals."
            )
        elif not price_higher and rsi_higher:
            divergence = (
                "\n\n**Bullish divergence detected:** Price has made a lower low while "
                "RSI has made a higher low. This suggests selling pressure is weakening "
                "and a reversal to the upside may be forming."
            )

        st.markdown(
            f"The Relative Strength Index (RSI) measures the speed and magnitude of price "
            f"changes to evaluate whether an asset is overbought or oversold. "
            f"The current RSI reading is **{last_rsi:.1f}**.\n\n"
            f"- **Above 70:** The asset has seen strong buying pressure and may be due for a correction.\n"
            f"- **Below 30:** The asset has seen strong selling pressure and may be due for a bounce.\n"
            f"- **40\u201360:** Neutral \u2014 no strong momentum signal.\n\n"
            f"**Current state:** {rsi_label}."
            f"{divergence}"
        )

    # ── MACD Deep Dive ────────────────────────────────────────────────────────
    with st.expander("MACD \u2014 Detailed Interpretation", expanded=True):
        last_macd = macd_line.dropna().iloc[-1]
        last_sig = macd_signal.dropna().iloc[-1]
        last_hist = macd_hist.dropna().iloc[-1]

        st.markdown(
            f"The MACD (Moving Average Convergence Divergence) tracks the relationship between "
            f"two exponential moving averages (12-period and 26-period EMA). A 9-period EMA of "
            f"the MACD line serves as the signal line.\n\n"
            f"**Current readings:**\n"
            f"- MACD line: **{last_macd:.4f}**\n"
            f"- Signal line: **{last_sig:.4f}**\n"
            f"- Histogram: **{last_hist:.4f}** ({'positive \u2014 bullish momentum' if last_hist >= 0 else 'negative \u2014 bearish momentum'})\n\n"
            f"**How to read:**\n"
            f"- When the MACD line crosses **above** the signal line, it generates a **buy signal**.\n"
            f"- When the MACD line crosses **below** the signal line, it generates a **sell signal**.\n"
            f"- The histogram shows the distance between the two lines \u2014 expanding bars mean "
            f"strengthening momentum, contracting bars mean weakening momentum.\n\n"
            f"**Current trend:** {macd_trend}."
        )

    # ── Overall Recommendation ────────────────────────────────────────────────
    st.divider()
    st.subheader("Overall Assessment")

    table, verdict, colour, guidance = _overall_recommendation(
        close, rsi_label, macd_trend, sma_enabled,
    )

    st.markdown(table)
    st.markdown("")
    getattr(st, colour)(f"**Overall signal: {verdict}**")
    st.markdown(guidance)
    st.caption(
        "This analysis is generated algorithmically from technical indicators and is for "
        "informational purposes only. It does not constitute financial advice. Always conduct "
        "your own research and consider your risk tolerance before making trading decisions."
    )


# ── Chart builders ─────────────────────────────────────────────────────────────

def _build_price_volume_chart(
    df: pd.DataFrame, ticker: str, chart_type: str, sma_enabled: dict
) -> go.Figure:
    close = df["Close"]
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.75, 0.25], vertical_spacing=0.03,
    )

    # Price trace
    if chart_type == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df.index, open=df["Open"], high=df["High"],
                low=df["Low"], close=close, name=ticker,
                increasing_line_color="#00cc96", decreasing_line_color="#ef553b",
            ),
            row=1, col=1,
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=close, mode="lines",
                name=ticker, line=dict(color="#636efa", width=1.5),
            ),
            row=1, col=1,
        )

    # SMA overlays
    for label, window in SMA_WINDOWS.items():
        if sma_enabled.get(label) and len(close) >= window:
            sma = close.rolling(window).mean()
            fig.add_trace(
                go.Scatter(
                    x=df.index, y=sma, mode="lines",
                    name=f"SMA {label}",
                    line=dict(color=SMA_COLORS[label], width=1, dash="dot"),
                ),
                row=1, col=1,
            )

    # Volume bars
    vol_colors = [
        "#00cc96" if c >= o else "#ef553b"
        for c, o in zip(close, df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index, y=df["Volume"], name="Volume",
            marker_color=vol_colors, showlegend=False,
        ),
        row=2, col=1,
    )

    fig.update_layout(
        height=540,
        margin=dict(l=0, r=0, t=8, b=0),
        legend=dict(orientation="h", y=1.02, x=0),
        yaxis_title="Price", yaxis2_title="Volume",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.1)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(128,128,128,0.1)")
    return fig


def _build_rsi_chart(df_index, rsi: pd.Series) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_index, y=rsi, mode="lines",
        name="RSI", line=dict(color="#636efa", width=1.5),
    ))
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(239,85,59,0.6)",
                  annotation_text="Overbought (70)")
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,204,150,0.6)",
                  annotation_text="Oversold (30)")
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(239,85,59,0.05)", line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(0,204,150,0.05)", line_width=0)
    fig.update_layout(
        height=200,
        margin=dict(l=0, r=0, t=4, b=0),
        yaxis=dict(range=[0, 100], title="RSI",
                   showgrid=True, gridcolor="rgba(128,128,128,0.1)"),
        xaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.1)"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        showlegend=False, hovermode="x unified",
    )
    return fig


def _build_macd_chart(df_index, macd, signal, histogram) -> go.Figure:
    hist_colors = ["#00cc96" if v >= 0 else "#ef553b" for v in histogram]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df_index, y=histogram, name="Histogram", marker_color=hist_colors,
    ))
    fig.add_trace(go.Scatter(
        x=df_index, y=macd, mode="lines",
        name="MACD", line=dict(color="#636efa", width=1.5),
    ))
    fig.add_trace(go.Scatter(
        x=df_index, y=signal, mode="lines",
        name="Signal", line=dict(color="#ef553b", width=1.5),
    ))
    fig.update_layout(
        height=220,
        margin=dict(l=0, r=0, t=4, b=0),
        yaxis=dict(title="MACD", showgrid=True, gridcolor="rgba(128,128,128,0.1)"),
        xaxis=dict(showgrid=True, gridcolor="rgba(128,128,128,0.1)"),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.1),
        hovermode="x unified",
    )
    return fig


# ── Tab renderer ───────────────────────────────────────────────────────────────

def render_analysis_tab():
    # ── Header: title + ticker input ──────────────────────────────────────────
    col_title, col_input, col_btn = st.columns([3, 1, 0.5])
    with col_title:
        st.title("Technical Analysis")
    with col_input:
        st.markdown("<div style='padding-top:12px'/>", unsafe_allow_html=True)
        ticker_input = st.text_input(
            "Ticker", placeholder="e.g. AAPL, STO.ST",
            label_visibility="collapsed", key="analysis_ticker_input",
        )
    with col_btn:
        st.markdown("<div style='padding-top:12px'/>", unsafe_allow_html=True)
        analyse_clicked = st.button("Analyse")

    # Validate on click
    if analyse_clicked and ticker_input.strip():
        symbol = ticker_input.strip().upper()
        # noinspection PyTypeChecker
        with st.spinner(f"Validating {symbol}\u2026"):
            if validate_ticker(symbol):
                st.session_state["analysis_ticker"] = symbol
            else:
                st.error(
                    f"**{symbol}** was not found on Yahoo Finance. "
                    "Check the symbol and try again "
                    "(e.g. use `.ST` for Stockholm, `.PA` for Paris)."
                )
                st.session_state.pop("analysis_ticker", None)

    ticker = st.session_state.get("analysis_ticker")
    if not ticker:
        st.info("Enter a ticker symbol above to begin analysis.")
        return

    st.markdown(f"### {ticker}")

    # ── Controls ──────────────────────────────────────────────────────────────
    ctrl_left, ctrl_right = st.columns([3, 1])
    with ctrl_left:
        period_label = st.radio(
            "Period", PERIODS, index=4, horizontal=True,
            label_visibility="collapsed",
        )
    with ctrl_right:
        chart_type = st.radio(
            "Chart type", ["Line", "Candlestick"], horizontal=True,
            label_visibility="collapsed",
        )

    cfg = PERIOD_CONFIG[period_label]
    if cfg["sma_ok"]:
        sma_cols = st.columns(len(SMA_WINDOWS))
        sma_enabled = {}
        for col, (label, _) in zip(sma_cols, SMA_WINDOWS.items()):
            with col:
                sma_enabled[label] = st.checkbox(f"SMA {label}", value=True)
    else:
        sma_enabled = {label: False for label in SMA_WINDOWS}

    # ── Fetch data ────────────────────────────────────────────────────────────
    # noinspection PyTypeChecker
    with st.spinner(f"Loading {ticker} data\u2026"):
        df = _fetch_history(ticker, period_label)

    if df.empty:
        st.warning("No data available for this ticker and period.")
        return

    close = df["Close"]

    # ── Price + Volume chart ──────────────────────────────────────────────────
    st.plotly_chart(
        _build_price_volume_chart(df, ticker, chart_type, sma_enabled),
        width="stretch",
    )

    # ── RSI ───────────────────────────────────────────────────────────────────
    st.subheader("RSI (14)")
    rsi = _compute_rsi(close)
    st.plotly_chart(_build_rsi_chart(df.index, rsi), width="stretch")

    rsi_label, rsi_method, rsi_rec = _rsi_analysis(rsi)
    getattr(st, rsi_method)(f"**{rsi_label}** \u2014 {rsi_rec}")

    # ── MACD ──────────────────────────────────────────────────────────────────
    st.subheader("MACD (12, 26, 9)")
    macd, macd_signal, macd_hist = _compute_macd(close)
    st.plotly_chart(
        _build_macd_chart(df.index, macd, macd_signal, macd_hist),
        width="stretch",
    )

    macd_trend, macd_method, macd_rec = _macd_analysis(macd, macd_signal, macd_hist)
    getattr(st, macd_method)(f"**{macd_trend}** \u2014 {macd_rec}")

    # ── Comprehensive Analysis ────────────────────────────────────────────────
    st.divider()
    st.subheader("Detailed Analysis & Trading Guidance")

    _render_detailed_analysis(
        ticker=ticker,
        close=close,
        df=df,
        rsi=rsi,
        rsi_label=rsi_label,
        macd_line=macd,
        macd_signal=macd_signal,
        macd_hist=macd_hist,
        macd_trend=macd_trend,
        sma_enabled=sma_enabled,
    )
