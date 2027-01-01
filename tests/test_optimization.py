import numpy as np
import pytest

from portfolio_engine.optimization import (
    load_market_data,
    prepare_optimization_data,
    optimize_minimum_variance,
    optimize_maximum_sharpe,
    generate_portfolio_report,
    generate_efficient_frontier,
    RISK_FREE_RATES
)


@pytest.mark.parametrize("market", ["nse", "us"])
def test_portfolio_weights(market):

    _, returns = load_market_data(market)

    expected_returns, covariance = (
        prepare_optimization_data(returns)
    )

    allocation, metrics = generate_portfolio_report(
        expected_returns,
        covariance,
        RISK_FREE_RATES[market]
    )

    for portfolio in allocation.columns:

        weights = allocation[portfolio].to_numpy(dtype=float)

        assert np.isclose(weights.sum(), 1.0)
        assert np.all(weights >= 0)
        assert np.all(weights <= 0.30 + 1e-6)


@pytest.mark.parametrize("market", ["nse", "us"])
def test_efficient_frontier(market):

    _, returns = load_market_data(market)

    expected_returns, covariance = (
        prepare_optimization_data(returns)
    )

    frontier = generate_efficient_frontier(
        expected_returns.values,
        covariance.values
    )

    assert not frontier.empty
    assert len(frontier) > 1

    assert np.all(
        frontier["Volatility"] >= 0
    )

    assert np.isfinite(
        frontier.to_numpy()
    ).all()


def test_minimum_variance_weights():

    expected_returns = np.array([0.10, 0.12, 0.15, 0.13])

    covariance = np.array([
        [0.04, 0.01, 0.02, 0.01],
        [0.01, 0.05, 0.01, 0.02],
        [0.02, 0.01, 0.06, 0.01],
        [0.01, 0.02, 0.01, 0.04]
    ])

    weights = optimize_minimum_variance(
        expected_returns,
        covariance
    )

    assert np.isclose(weights.sum(), 1)
    assert np.all(weights >= 0)
    assert np.all(weights <= 0.30 + 1e-6)