import pandas as pd
import plotly.express as px
from pathlib import Path


def load_risk_report(market):

    path = Path(f"data/processed/{market}/risk/risk_report.csv")

    return pd.read_csv(path, index_col=0)


def plot_var_cvar(report):

    data = report.reset_index(names="Asset")

    data = data.melt(
        id_vars="Asset",
        value_vars=["Daily VaR 95%", "Daily CVaR 95%"],
        var_name="Risk Metric",
        value_name="Loss"
    )

    fig = px.bar(
        data,
        x="Asset",
        y="Loss",
        color="Risk Metric",
        barmode="group",
        title="Historical VaR vs CVaR (95%)"
    )

    fig.update_layout(
        yaxis_tickformat=".2%",
        xaxis_tickangle=-45
    )

    return fig


def plot_max_drawdown(report):

    data = report.reset_index(names="Asset")

    fig = px.bar(
        data,
        x="Asset",
        y="Maximum Drawdown",
        title="Maximum Historical Drawdown",
        color="Maximum Drawdown",
        color_continuous_scale="Reds"
    )

    fig.update_layout(
        yaxis_tickformat=".2%",
        xaxis_tickangle=-45
    )

    return fig


def plot_beta(report):

    data = report.reset_index(names="Asset")

    fig = px.bar(
        data,
        x="Asset",
        y="Beta",
        title="Asset Beta Relative to Market Benchmark"
    )

    fig.add_hline(
        y=1,
        line_dash="dash",
        annotation_text="Benchmark Beta = 1"
    )

    fig.update_layout(xaxis_tickangle=-45)

    return fig


if __name__ == "__main__":

    market = "nse"

    report = load_risk_report(market)

    plot_var_cvar(report).show()
    plot_max_drawdown(report).show()
    plot_beta(report).show()