import streamlit as st
import pandas as pd
import plotly.express as px
import subprocess
import sys
from pathlib import Path


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Financial Risk & Portfolio Engine",
    page_icon="📊",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

PIPELINE_SCRIPT = PROJECT_ROOT / "scripts" / "run_pipeline.py"

def ensure_data_exists():
    required_files = [
        "cleaned_prices.csv",
        "risk/risk_report.csv",
        "performance/performance_report.csv",
        "optimization/portfolio_allocations.csv",
        "optimization/portfolio_metrics.csv",
        "optimization/efficient_frontier.csv",
        "simulation/simulation_percentiles.csv",
        "simulation/simulation_final_values.csv",
        "simulation/simulation_summary.csv",
        "backtesting/backtest_metrics.csv",
        "backtesting/equity_curves.csv",
    ]

    markets = ["nse", "us"]

    missing = any(
        not (PROJECT_ROOT / "data" / "processed" / market / file).exists()
        for market in markets
        for file in required_files
    )

    if missing:
        with st.spinner("Generating financial analytics. This may take a few minutes..."):
            subprocess.run(
                [sys.executable, str(PIPELINE_SCRIPT)],
                cwd=PROJECT_ROOT,
                check=True,
            )

ensure_data_exists()

# --------------------------------------------------
# DATA LOADER
# --------------------------------------------------

@st.cache_data
def load_csv(path, index_col=None, parse_dates=False):

    if not path.exists():
        return None

    return pd.read_csv(
        path,
        index_col=index_col,
        parse_dates=parse_dates
    )


def market_path(market, filename, folder=""):

    return (
        PROJECT_ROOT
        / "data"
        / "processed"
        / market
        / folder
        / filename
    )


def display_missing(name):

    st.info(f"{name} data is not available yet.")


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Portfolio Engine")

market_label = st.sidebar.selectbox(
    "Select Market",
    ["Indian Market (NSE)", "US Market"]
)

market = (
    "nse"
    if market_label == "Indian Market (NSE)"
    else "us"
)

st.sidebar.divider()

st.sidebar.caption(
    "Quantitative Financial Analytics Platform"
)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("Financial Risk & Portfolio Optimization Engine")

st.markdown(
    "Analyze financial markets, measure portfolio risk, "
    "optimize asset allocations and evaluate investment strategies."
)

st.caption(f"Selected Market: {market_label}")

st.divider()


# --------------------------------------------------
# LOAD MARKET DATA
# --------------------------------------------------

prices = load_csv(
    market_path(market, "cleaned_prices.csv"),
    index_col=0,
    parse_dates=True
)

if prices is None:
    st.error("Market price data not found. Run the data pipeline first.")
    st.stop()

benchmark = "^NSEI" if market == "nse" else "^GSPC"

asset_columns = [
    col for col in prices.columns
    if col != benchmark
]

latest_prices = prices.iloc[-1]

col1, col2, col3 = st.columns(3)

col1.metric("Available Assets", len(asset_columns))

col2.metric(
    "Latest Data Date",
    str(prices.index[-1].date())
)

col3.metric(
    "Latest Benchmark Value",
    f"{latest_prices[benchmark]:,.2f}"
)


# --------------------------------------------------
# DASHBOARD NAVIGATION
# --------------------------------------------------

tabs = st.tabs([
    "Market Overview",
    "Risk Analytics",
    "Performance",
    "Optimization",
    "Monte Carlo",
    "Backtesting"
])


# --------------------------------------------------
# 1. MARKET OVERVIEW
# --------------------------------------------------

with tabs[0]:

    st.subheader("Market Overview")

    normalized_prices = (
        prices / prices.iloc[0]
    ) * 100

    fig = px.line(
        normalized_prices,
        title="Normalized Market Price Performance",
        labels={
            "value": "Indexed Price (Base = 100)",
            "index": "Date"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Latest Asset Prices")

    st.dataframe(
        latest_prices.to_frame("Latest Price"),
        use_container_width=True
    )


# --------------------------------------------------
# 2. RISK ANALYTICS
# --------------------------------------------------

with tabs[1]:

    st.subheader("Portfolio Risk Analysis")

    risk = load_csv(
        market_path(
            market,
            "risk_report.csv",
            "risk"
        ),
        index_col=0
    )

    if risk is not None:

        st.dataframe(risk, use_container_width=True)

        selected_metric = st.selectbox(
            "Select Risk Metric",
            risk.columns
        )

        fig = px.bar(
            risk.reset_index(),
            x=risk.index.name or "index",
            y=selected_metric,
            title=selected_metric
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        display_missing("Risk analytics")


# --------------------------------------------------
# 3. PERFORMANCE ANALYTICS
# --------------------------------------------------

with tabs[2]:

    st.subheader("Performance Analytics")

    performance = load_csv(
        market_path(
            market,
            "performance_report.csv",
            "performance"
        ),
        index_col=0
    )

    if performance is not None:

        st.dataframe(
            performance.round(4),
            use_container_width=True
        )

        selected_metric = st.selectbox(
            "Performance Metric",
            performance.columns
        )

        fig = px.bar(
            performance.reset_index(),
            x=performance.index.name or "index",
            y=selected_metric,
            title=selected_metric
        )

        st.plotly_chart(fig, use_container_width=True)

    else:
        display_missing("Performance analytics")


# --------------------------------------------------
# 4. PORTFOLIO OPTIMIZATION
# --------------------------------------------------

with tabs[3]:

    st.subheader("Portfolio Optimization")

    allocation = load_csv(
        market_path(
            market,
            "portfolio_allocations.csv",
            "optimization"
        ),
        index_col=0
    )

    metrics = load_csv(
        market_path(
            market,
            "portfolio_metrics.csv",
            "optimization"
        ),
        index_col=0
    )

    frontier = load_csv(
        market_path(
            market,
            "efficient_frontier.csv",
            "optimization"
        )
    )

    if allocation is not None and metrics is not None:

        portfolio_name = st.selectbox(
            "Select Portfolio",
            ["Minimum Variance", "Maximum Sharpe"]
        )

        selected_weights = allocation[portfolio_name]

        selected_metrics = metrics.loc[portfolio_name]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Expected Annual Return",
            f"{selected_metrics['Return']:.2%}"
        )

        col2.metric(
            "Annualized Volatility",
            f"{selected_metrics['Volatility']:.2%}"
        )

        col3.metric(
            "Sharpe Ratio",
            f"{selected_metrics['Sharpe Ratio']:.3f}"
        )

        st.subheader("Asset Allocation")

        fig = px.pie(
            names=selected_weights.index,
            values=selected_weights.values,
            hole=0.45,
            title=f"{portfolio_name} Allocation"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            (selected_weights * 100).to_frame(
                "Allocation (%)"
            ).round(2),
            use_container_width=True
        )

    if frontier is not None:

        st.subheader("Efficient Frontier")

        fig = px.scatter(
            frontier,
            x="Volatility",
            y="Return",
            title="Risk vs Expected Return"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

# --------------------------------------------------
# 5. MONTE CARLO SIMULATION
# --------------------------------------------------

with tabs[4]:

    st.subheader("Monte Carlo Simulation")

    simulation_summary = load_csv(
        market_path(
            market,
            "simulation_summary.csv",
            "simulation"
        )
    )

    percentiles = load_csv(
        market_path(
            market,
            "simulation_percentiles.csv",
            "simulation"
        )
    )

    final_values = load_csv(
        market_path(
            market,
            "simulation_final_values.csv",
            "simulation"
        )
    )

    if simulation_summary is not None:

        st.write("Simulation Summary")

        st.dataframe(
            simulation_summary,
            use_container_width=True
        )

    if percentiles is not None:

        fig = px.line(
            percentiles,
            x="Day",
            y=[
                "5th Percentile",
                "Median",
                "95th Percentile"
            ],
            title="Monte Carlo Simulation Paths"
        )

        st.plotly_chart(fig, use_container_width=True)

    if final_values is not None:

        fig = px.histogram(
            final_values,
            x="Final Portfolio Value",
            nbins=50,
            title="Final Portfolio Value Distribution"
        )

        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# 6. HISTORICAL BACKTESTING
# --------------------------------------------------

with tabs[5]:

    st.subheader("Historical Portfolio Backtesting")

    backtest_metrics = load_csv(
        market_path(
            market,
            "backtest_metrics.csv",
            "backtesting"
        ),
        index_col=0
    )

    equity_curves = load_csv(
        market_path(
            market,
            "equity_curves.csv",
            "backtesting"
        ),
        index_col=0,
        parse_dates=True
    )

    if backtest_metrics is not None:

        st.write("Backtesting Performance")

        st.dataframe(
            backtest_metrics.round(4),
            use_container_width=True
        )

    if equity_curves is not None:

        fig = px.line(
            equity_curves,
            title="Portfolio vs Benchmark Performance"
        )

        st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Financial Risk & Portfolio Optimization Engine | "
    "Educational Quantitative Research Project"
)