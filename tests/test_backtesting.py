import numpy as np
import pandas as pd

from portfolio_engine.backtesting import (
    calculate_backtest_metrics
)


def test_backtest_metrics():

    returns = pd.Series(
        [0.01, -0.02, 0.03, 0.01, -0.01]
    )

    metrics = calculate_backtest_metrics(returns)

    assert np.isfinite(
        list(metrics.values())
    ).all()

    assert metrics["Annualized Volatility"] >= 0

    assert metrics["Maximum Drawdown"] <= 0


def test_positive_returns():

    returns = pd.Series(
        [0.01, 0.02, 0.015, 0.01]
    )

    metrics = calculate_backtest_metrics(returns)

    assert metrics["Total Return"] > 0
    assert metrics["CAGR"] > 0