import numpy as np
import pandas as pd

from portfolio_engine.simulation import (
    run_monte_carlo,
    calculate_portfolio_returns,
    load_portfolio_data
)


def test_monte_carlo_output():

    returns = pd.Series(
        np.random.default_rng(42).normal(
            0.0005, 0.01, 500
        )
    )

    percentiles, final_values, summary = run_monte_carlo(
        returns,
        num_simulations=1000,
        trading_days=252
    )

    assert percentiles.shape == (253, 4)
    assert len(final_values) == 1000
    assert np.isfinite(final_values).all()
    assert (final_values > 0).all()


def test_percentile_order():

    returns = pd.Series(
        np.random.default_rng(42).normal(
            0.0005, 0.01, 500
        )
    )

    percentiles, _, _ = run_monte_carlo(
        returns,
        num_simulations=1000
    )

    assert np.all(
        percentiles["5th Percentile"]
        <= percentiles["Median"]
    )

    assert np.all(
        percentiles["Median"]
        <= percentiles["95th Percentile"]
    )


def test_portfolio_returns():

    returns = pd.DataFrame({
        "A": [0.01, 0.02, -0.01],
        "B": [0.02, -0.01, 0.03]
    })

    weights = pd.Series({
        "A": 0.5,
        "B": 0.5
    })

    result = calculate_portfolio_returns(
        returns,
        weights
    )

    expected = np.array([0.015, 0.005, 0.01])

    assert np.allclose(np.asarray(result.values), expected)