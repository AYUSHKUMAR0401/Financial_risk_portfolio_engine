import pandas as pd
import plotly.graph_objects as go

from pathlib import Path
from typing import cast


def plot_efficient_frontier(market):

    market = market.lower()

    output_dir = Path(
        f"data/processed/{market}/optimization"
    )

    frontier = pd.read_csv(
        output_dir / "efficient_frontier.csv"
    )

    metrics = pd.read_csv(
        output_dir / "portfolio_metrics.csv",
        index_col=0
    )

    fig = go.Figure()

    # Efficient frontier
    fig.add_trace(
        go.Scatter(
            x=frontier["Volatility"] * 100,
            y=frontier["Return"] * 100,
            mode="lines+markers",
            name="Efficient Frontier"
        )
    )

    # MVP and Maximum Sharpe portfolios
    for portfolio in ["Minimum Variance", "Maximum Sharpe"]:

        fig.add_trace(
            go.Scatter(
                x=[cast(float, metrics.loc[portfolio, "Volatility"]) * 100],
                y=[cast(float, metrics.loc[portfolio, "Return"]) * 100],
                mode="markers",
                marker=dict(size=13),
                name=portfolio
            )
        )

    fig.update_layout(
        title=f"{market.upper()} Efficient Frontier",
        xaxis_title="Annualized Volatility (%)",
        yaxis_title="Annualized Expected Return (%)",
        template="plotly_white",
        hovermode="closest"
    )

    fig.show()


if __name__ == "__main__":

    plot_efficient_frontier("us")
    plot_efficient_frontier("nse")