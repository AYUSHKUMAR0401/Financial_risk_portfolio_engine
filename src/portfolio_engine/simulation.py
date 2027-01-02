import numpy as np
import pandas as pd

from pathlib import Path
from portfolio_engine.config import BENCHMARKS


TRADING_DAYS = 252
NUM_SIMULATIONS = 10_000
INITIAL_INVESTMENT = 100_000

RANDOM_SEED = 42


def load_portfolio_data(market, portfolio="Maximum Sharpe"):

    market = market.lower()

    if market not in BENCHMARKS:
        raise ValueError("Market must be 'nse' or 'us'.")

    prices_path = Path(
        f"data/processed/{market}/cleaned_prices.csv"
    )

    allocation_path = Path(
        f"data/processed/{market}/optimization/portfolio_allocations.csv"
    )

    if not prices_path.exists() or not allocation_path.exists():
        raise FileNotFoundError("Required market or allocation data is missing.")

    prices = pd.read_csv(
        prices_path,
        index_col=0,
        parse_dates=True
    ).sort_index()

    allocations = pd.read_csv(
        allocation_path,
        index_col=0
    )

    if portfolio not in allocations.columns:
        raise ValueError(f"Portfolio '{portfolio}' not found.")

    weights = allocations[portfolio]

    # Exclude the market benchmark.
    asset_prices = prices.drop(
        columns=[BENCHMARKS[market]]
    )

    # Select assets present in the optimized allocation.
    asset_prices = asset_prices[weights.index]

    returns = asset_prices.pct_change(
        fill_method=None
    ).dropna(how="any")

    return returns, weights


def calculate_portfolio_returns(returns, weights):

    weights = weights.reindex(returns.columns)

    if weights.isna().any():
        raise ValueError("Portfolio weights do not match asset columns.")

    if not np.isclose(weights.sum(), 1.0):
        raise ValueError("Portfolio weights must sum to 1.")

    portfolio_returns = returns.dot(weights)

    return portfolio_returns


def run_monte_carlo(
    portfolio_returns,
    initial_investment=INITIAL_INVESTMENT,
    num_simulations=NUM_SIMULATIONS,
    trading_days=TRADING_DAYS
):
    """Simulate future portfolio values using geometric Brownian motion."""

    if num_simulations <= 0 or trading_days <= 0:
        raise ValueError("Simulation count and trading days must be positive.")

    if initial_investment <= 0:
        raise ValueError("Initial investment must be positive.")

    if portfolio_returns.empty or not np.isfinite(portfolio_returns).all():
        raise ValueError("Portfolio returns must be non-empty and finite.")

    daily_mean = portfolio_returns.mean()
    daily_volatility = portfolio_returns.std(ddof=1)

    annual_return = daily_mean * trading_days
    annual_volatility = daily_volatility * np.sqrt(trading_days)

    if annual_volatility <= 0:
        raise ValueError("Portfolio volatility must be positive.")

    rng = np.random.default_rng(RANDOM_SEED)

    # GBM log-return parameters.
    daily_drift = (
        annual_return - 0.5 * annual_volatility ** 2
    ) / trading_days

    daily_random_component = (
        annual_volatility / np.sqrt(trading_days)
    )

    random_returns = rng.normal(
        loc=daily_drift,
        scale=daily_random_component,
        size=(trading_days, num_simulations)
    )

    # Simulate cumulative portfolio values.
    cumulative_returns = np.exp(
        np.cumsum(random_returns, axis=0)
    )

    simulated_values = initial_investment * cumulative_returns

    # Include the initial investment as day zero.
    simulated_values = np.vstack([
        np.full(num_simulations, initial_investment),
        simulated_values
    ])

    # Daily percentile paths.
    percentile_paths = pd.DataFrame({
        "Day": np.arange(trading_days + 1),
        "5th Percentile": np.percentile(
            simulated_values, 5, axis=1
        ),
        "Median": np.percentile(
            simulated_values, 50, axis=1
        ),
        "95th Percentile": np.percentile(
            simulated_values, 95, axis=1
        )
    })

    final_values = simulated_values[-1, :]

    summary = pd.DataFrame({
        "Metric": [
            "Initial Investment",
            "Expected Annual Return",
            "Annualized Volatility",
            "Mean Final Value",
            "Median Final Value",
            "5th Percentile Final Value",
            "95th Percentile Final Value",
            "Probability of Loss"
        ],
        "Value": [
            initial_investment,
            annual_return,
            annual_volatility,
            np.mean(final_values),
            np.median(final_values),
            np.percentile(final_values, 5),
            np.percentile(final_values, 95),
            np.mean(final_values < initial_investment)
        ]
    })

    return percentile_paths, final_values, summary


def run_simulation(market):

    print(f"\nRunning Monte Carlo simulation: {market.upper()}")

    returns, weights = load_portfolio_data(market)

    portfolio_returns = calculate_portfolio_returns(
        returns,
        weights
    )

    percentile_paths, final_values, summary = run_monte_carlo(
        portfolio_returns
    )

    output_dir = Path(
        f"data/processed/{market}/simulation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    percentile_paths.to_csv(
        output_dir / "simulation_percentiles.csv",
        index=False
    )

    pd.DataFrame({
        "Final Portfolio Value": final_values
    }).to_csv(
        output_dir / "simulation_final_values.csv",
        index=False
    )

    summary.to_csv(
        output_dir / "simulation_summary.csv",
        index=False
    )

    print("\nSIMULATION SUMMARY")
    print(summary.to_string(index=False))

    print("\nResults saved to:", output_dir)

    return percentile_paths, final_values, summary


if __name__ == "__main__":

    nse_results = run_simulation("nse")
    us_results = run_simulation("us")