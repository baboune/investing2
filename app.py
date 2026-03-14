import streamlit as st

from db.database import init_db
from views.main_tab import render_main_tab
from views.portfolio_tab import render_portfolio_tab
from views.allocation_tab import render_allocation_tab
from views.analysis_tab import render_analysis_tab

st.set_page_config(page_title="Investment Dashboard", layout="wide")

init_db()

tab_main, tab_portfolio, tab_allocation, tab_analysis = st.tabs(
    ["🌐 Main", "📊 Portfolio Analysis", "🎯 Strategic Asset Allocation", "📈 Analysis"]
)

with tab_main:
    render_main_tab()

with tab_portfolio:
    render_portfolio_tab()

with tab_allocation:
    render_allocation_tab()

with tab_analysis:
    render_analysis_tab()
