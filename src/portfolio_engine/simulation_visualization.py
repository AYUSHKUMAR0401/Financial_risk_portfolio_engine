import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

from pathlib import Path


INITIAL_INVESTMENT = 100_000


def plot_simulation(market):

    market = market.lower()

    output_dir = Path(
        f"data/processed/{market}/simulation"
    )

    percentile_path = output_dir / "simulation_percentiles.csv"
    final_values_path = output_dir / "simulation_final_values.csv"

    percentiles = pd.read_csv(percentile_path)
    final_values = pd.read_csv(final_values_path)

    # 1. Monte Carlo fan chart
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=percentiles["Day"],
        y=percentiles["95th Percentile"],
        mode="lines",
        line=dict(width=0),
        showlegend=False
    ))

    fig.add_trace(go.Scatter(
        x=percentiles["Day"],
        y=percentiles["5th Percentile"],
        mode="lines",
        line=dict(width=0),
        fill="tonexty",
        name="5th–95th Percentile Range"
    ))

    fig.add_trace(go.Scatter(
        x=percentiles["Day"],
        y=percentiles["Median"],
        mode="lines",
        name="Median Portfolio Value"
    ))

    fig.add_hline(
        y=INITIAL_INVESTMENT,
        line_dash="dash",
        annotation_text="Initial Investment"
    )

    fig.update_layout(
        title=f"{market.upper()} Monte Carlo Simulation",
        xaxis_title="Trading Days",
        yaxis_title="Portfolio Value",
        template="plotly_white"
    )

    fig.show()

    # 2. Final portfolio value distribution
    distribution = px.histogram(
        final_values,
        x="Final Portfolio Value",
        nbins=50,
        title=f"{market.upper()} Final Portfolio Value Distribution"
    )

    distribution.add_vline(
        x=INITIAL_INVESTMENT,
        line_dash="dash",
        annotation_text="Initial Investment"
    )

    distribution.update_layout(
        xaxis_title="Final Portfolio Value",
        yaxis_title="Number of Simulations",
        template="plotly_white"
    )

    distribution.show()


if __name__ == "__main__":

    plot_simulation("us")
    plot_simulation("nse")