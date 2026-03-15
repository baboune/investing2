import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px

from data.fetcher import fetch_current_price
from db.database import (
    get_allocation_tickers, add_allocation_ticker, remove_allocation_ticker,
)


def render_allocation_tab():
    st.title("Strategic Asset Allocation")

    # ── Ticker management ──────────────────────────────────────────────────────
    st.subheader("Holdings")

    with st.form("add_allocation_ticker"):
        c1, c2, c3 = st.columns(3)
        with c1:
            al_ticker = st.text_input("Ticker")
        with c2:
            al_entry = st.number_input("Entry Price", min_value=0.0, value=100.0, step=0.01)
        with c3:
            al_target = st.number_input(
                "Target Allocation (%)", min_value=0.0, max_value=100.0, value=10.0, step=0.5
            )
        if st.form_submit_button("Add / Update") and al_ticker.strip():
            add_allocation_ticker(al_ticker.strip(), al_entry, al_target)
            st.success(f"Saved {al_ticker.upper()}")
            st.cache_data.clear()

    alloc_rows = get_allocation_tickers()

    if not alloc_rows:
        st.info("Add holdings above to get started.")
        return

    remove_alloc = st.selectbox("Remove holding", ["—"] + [r["ticker"] for r in alloc_rows])
    if st.button("Remove holding") and remove_alloc != "—":
        remove_allocation_ticker(remove_alloc)
        st.rerun()

    # ── Holdings table (editable) ────────────────────────────────────────────────
    records = []
    for row in alloc_rows:
        t     = row["ticker"]
        entry = row["entry_price"]
        curr  = fetch_current_price(t)
        pct_v = ((curr - entry) / entry * 100) if entry and not np.isnan(curr) else float("nan")
        records.append({
            "Ticker":           t,
            "Name":             row["name"],
            "Entry Price":      entry,
            "Current Price":    round(curr, 2) if not np.isnan(curr) else None,
            "% Change":         round(pct_v, 2) if not np.isnan(pct_v) else None,
            "Target Alloc (%)": row["target_pct"],
        })

    edit_df = pd.DataFrame(records)

    # Compute current allocation % from current prices
    total_value = edit_df["Current Price"].sum()
    if total_value > 0:
        edit_df.insert(
            edit_df.columns.get_loc("Target Alloc (%)"),
            "Current Alloc (%)",
            (edit_df["Current Price"] / total_value * 100).round(2),
        )
    else:
        edit_df.insert(
            edit_df.columns.get_loc("Target Alloc (%)"),
            "Current Alloc (%)",
            None,
        )

    edited = st.data_editor(
        edit_df,
        width="stretch",
        hide_index=True,
        disabled=["Ticker", "Current Price", "% Change", "Current Alloc (%)"],
        column_config={
            "Ticker":            st.column_config.TextColumn("Ticker"),
            "Name":              st.column_config.TextColumn("Name"),
            "Entry Price":       st.column_config.NumberColumn("Entry Price", min_value=0.0, step=0.01, format="%.2f"),
            "Current Price":     st.column_config.NumberColumn("Current Price", format="%.2f"),
            "% Change":          st.column_config.NumberColumn("% Change", format="%.2f"),
            "Current Alloc (%)": st.column_config.NumberColumn("Current Alloc (%)", format="%.2f"),
            "Target Alloc (%)":  st.column_config.NumberColumn("Target Alloc (%)", min_value=0.0, max_value=100.0, step=0.5, format="%.1f"),
        },
        key="allocation_editor",
    )

    # Persist any edits back to the DB
    for _, row in edited.iterrows():
        orig = next((r for r in records if r["Ticker"] == row["Ticker"]), None)
        if orig and (row["Entry Price"] != orig["Entry Price"]
                     or row["Target Alloc (%)"] != orig["Target Alloc (%)"]
                     or row["Name"] != orig["Name"]):
            add_allocation_ticker(row["Ticker"], row["Entry Price"], row["Target Alloc (%)"], row["Name"])
            st.cache_data.clear()

    st.divider()

    # ── Allocation charts ──────────────────────────────────────────────────────
    st.subheader("Allocation: Current vs Target")

    prices = {r["Ticker"]: r["Current Price"] for r in records if isinstance(r["Current Price"], float)}
    total  = sum(prices.values())

    if total <= 0:
        st.warning("Could not fetch current prices. Check ticker symbols.")
        return

    current_pct = {t: v / total * 100 for t, v in prices.items()}
    target_pct  = {r["ticker"]: r["target_pct"] for r in alloc_rows}

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Current Allocation**")
        fig_curr = px.pie(
            names=list(current_pct.keys()), values=list(current_pct.values()), hole=0.35,
        )
        fig_curr.update_traces(textinfo="label+percent")
        fig_curr.update_layout(height=380, showlegend=False)
        st.plotly_chart(fig_curr, width="stretch")

    with col2:
        st.markdown("**Target Allocation**")
        tgt_vals = {t: p for t, p in target_pct.items() if t in prices}
        if tgt_vals:
            fig_tgt = px.pie(
                names=list(tgt_vals.keys()), values=list(tgt_vals.values()), hole=0.35,
            )
            fig_tgt.update_traces(textinfo="label+percent")
            fig_tgt.update_layout(height=380, showlegend=False)
            st.plotly_chart(fig_tgt, width="stretch")

    # ── Drift analysis ─────────────────────────────────────────────────────────
    st.subheader("Allocation Drift")

    drift_data = [
        {
            "Ticker":       t,
            "Current (%)":  round(current_pct.get(t, 0), 2),
            "Target (%)":   round(target_pct.get(t, 0), 2),
            "Drift (%)":    round(current_pct.get(t, 0) - target_pct.get(t, 0), 2),
            "Action":       (
                "Trim"   if current_pct.get(t, 0) - target_pct.get(t, 0) >  1 else
                "Top-up" if current_pct.get(t, 0) - target_pct.get(t, 0) < -1 else
                "Hold"
            ),
        }
        for t in prices
    ]
    drift_df = pd.DataFrame(drift_data)

    def color_drift(val):
        if isinstance(val, (int, float)):
            if val > 1:
                return "color: #ef553b"
            if val < -1:
                return "color: #00cc96"
        return ""

    st.dataframe(
        drift_df.style.map(color_drift, subset=["Drift (%)"]),
        width="stretch", hide_index=True,
    )

    fig_d = px.bar(
        drift_df, x="Ticker", y="Drift (%)",
        color="Drift (%)",
        color_continuous_scale=["#00cc96", "#ffffff", "#ef553b"],
        color_continuous_midpoint=0,
    )
    fig_d.add_hline(y=0, line_dash="dash", line_color="gray")
    fig_d.update_layout(height=320, showlegend=False)
    st.plotly_chart(fig_d, width="stretch")
