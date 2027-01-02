from pathlib import Path
import pandas as pd
import pytest


@pytest.mark.parametrize("market", ["nse", "us"])
def test_dashboard_data_files(market):

    base = Path("data/processed") / market

    required_files = [
        "cleaned_prices.csv",
        "statistics/daily_returns.csv",
        "risk/risk_report.csv",
        "performance/performance_report.csv",
        "optimization/portfolio_allocations.csv",
        "optimization/portfolio_metrics.csv",
        "optimization/efficient_frontier.csv",
        "simulation/simulation_percentiles.csv",
        "simulation/simulation_final_values.csv",
        "simulation/simulation_summary.csv",
        "backtesting/backtest_metrics.csv",
        "backtesting/equity_curves.csv"
    ]

    for file in required_files:

        path = base / file

        assert path.exists(), f"Missing file: {path}"

        data = pd.read_csv(path)

        assert not data.empty, f"Empty file: {path}"


@pytest.mark.parametrize("market", ["nse", "us"])
def test_dashboard_optimization_data(market):

    base = Path("data/processed") / market / "optimization"

    allocations = pd.read_csv(
        base / "portfolio_allocations.csv",
        index_col=0
    )

    assert "Minimum Variance" in allocations.columns
    assert "Maximum Sharpe" in allocations.columns

    for portfolio in allocations.columns:

        weights = allocations[portfolio].to_numpy(dtype=float)

        assert abs(weights.sum() - 1) < 1e-6
        assert (weights >= 0).all()
        assert (weights <= 0.30 + 1e-6).all()


@pytest.mark.parametrize("market", ["nse", "us"])
def test_dashboard_simulation_data(market):

    path = (
        Path("data/processed")
        / market
        / "simulation"
        / "simulation_final_values.csv"
    )

    data = pd.read_csv(path)

    assert len(data) == 10_000
    assert data["Final Portfolio Value"].notna().all()
    assert (data["Final Portfolio Value"] > 0).all()