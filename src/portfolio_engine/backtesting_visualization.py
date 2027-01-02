import pandas as pd
import plotly.graph_objects as go

from pathlib import Path


def plot_backtest(market):

    market = market.lower()

    output_dir = Path(
        f"data/processed/{market}/backtesting"
    )

    equity_curves = pd.read_csv(
        output_dir / "equity_curves.csv",
        index_col=0,
        parse_dates=True
    )

    metrics = pd.read_csv(
        output_dir / "backtest_metrics.csv",
        index_col=0
    )

    # 1. Equity curve comparison
    fig = go.Figure()

    for column in equity_curves.columns:

        fig.add_trace(
            go.Scatter(
                x=equity_curves.index,
                y=equity_curves[column],
                mode="lines",
                name=column
            )
        )

    fig.update_layout(
        title=f"{market.upper()} Portfolio Backtesting",
        xaxis_title="Date",
        yaxis_title="Portfolio Value",
        template="plotly_white",
        hovermode="x unified"
    )

    fig.show()

    # 2. Performance comparison
    performance_metrics = [
        "CAGR",
        "Annualized Volatility",
        "Sharpe Ratio",
        "Maximum Drawdown"
    ]

    for metric in performance_metrics:

        fig = go.Figure()

        fig.add_trace(
            go.Bar(
                x=metrics.index,
                y=metrics[metric],
                name=metric
            )
        )

        fig.update_layout(
            title=f"{market.upper()} - {metric}",
            xaxis_title="Portfolio",
            yaxis_title=metric,
            template="plotly_white"
        )

        fig.show()


if __name__ == "__main__":

    plot_backtest("nse")
    plot_backtest("us")