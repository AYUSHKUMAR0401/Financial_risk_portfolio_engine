import streamlit as st

st.set_page_config(
    page_title="Financial Risk & Portfolio Engine",
    page_icon="📊",
    layout="wide"
)

st.title("Financial Risk & Portfolio Optimization Engine")

st.write(
    "Quantitative financial analytics "
    "and portfolio optimization platform."
)

market = st.sidebar.selectbox(
    "Select Market",
    ["Indian Market (NSE)", "US Market"]
)

st.subheader("Market Overview")

st.info(f"Selected Market: {market}")

st.metric("Project Status", "Development")