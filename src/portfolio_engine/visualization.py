import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from typing import Any, cast


def load_statistics(market):
    base = Path(f"data/processed/{market}/statistics")

    return {
        "returns": pd.read_csv(
            base / "daily_returns.csv",
            index_col=0,
            parse_dates=True
        ),
        "correlation": pd.read_csv(
            base / "correlation_matrix.csv",
            index_col=0
        ),
        "rolling_volatility": pd.read_csv(
            base / "rolling_volatility.csv",
            index_col=0,
            parse_dates=True
        )
    }


def plot_correlation_heatmap(correlation):
    fig = px.imshow(
        correlation,
        text_auto=cast(Any ,".2f"),
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Asset Correlation Heatmap"
    )

    fig.update_layout(height=750)
    return fig


def plot_returns_distribution(returns):
    data = returns.melt(
        var_name="Asset",
        value_name="Daily Return"
    )

    fig = px.histogram(
        data,
        x="Daily Return",
        color="Asset",
        marginal="box",
        opacity=0.6,
        title="Daily Returns Distribution",
        barmode="overlay"
    )

    return fig


def plot_rolling_volatility(rolling_volatility):
    fig = go.Figure()

    for column in rolling_volatility.columns:
        fig.add_trace(
            go.Scatter(
                x=rolling_volatility.index,
                y=rolling_volatility[column],
                mode="lines",
                name=column
            )
        )

    fig.update_layout(
        title="30-Day Rolling Annualized Volatility",
        xaxis_title="Date",
        yaxis_title="Annualized Volatility",
        hovermode="x unified"
    )

    return fig


def plot_cumulative_returns(returns):
    cumulative = (1 + returns).cumprod() - 1

    fig = go.Figure()

    for column in cumulative.columns:
        fig.add_trace(
            go.Scatter(
                x=cumulative.index,
                y=cumulative[column] * 100,
                mode="lines",
                name=column
            )
        )

    fig.update_layout(
        title="Cumulative Returns",
        xaxis_title="Date",
        yaxis_title="Return (%)",
        hovermode="x unified"
    )

    return fig


if __name__ == "__main__":

    market = "us"

    results = load_statistics(market)

    plot_correlation_heatmap(
        results["correlation"]
    ).show()

    plot_returns_distribution(
        results["returns"]
    ).show()

    plot_rolling_volatility(
        results["rolling_volatility"]
    ).show()

    plot_cumulative_returns(
        results["returns"]
    ).show()