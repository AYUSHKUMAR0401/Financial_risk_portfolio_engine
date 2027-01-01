import numpy as np
import pandas as pd

from pathlib import Path
from scipy.optimize import minimize

from portfolio_engine.config import BENCHMARKS

TRADING_DAYS = 252

RISK_FREE_RATES = {
    "nse": 0.06,
    "us": 0.04
}

MAX_WEIGHT = 0.30  # Maximum weight for any single asset in the portfolio
MIN_WEIGHT = 0.00   # Minimum weight for any single asset in the portfolio
def load_market_data(market):
    """Load cleaned prices and prepare asset returns."""

    market = market.lower()

    if market not in BENCHMARKS:
        raise ValueError("Market must be 'nse' or 'us'.")

    path = Path(
        f"data/processed/{market}/cleaned_prices.csv"
    )

    if not path.exists():
        raise FileNotFoundError(path)

    prices = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    ).sort_index()

    benchmark = BENCHMARKS[market]

    if benchmark not in prices.columns:
        raise ValueError(f"Benchmark {benchmark} is missing.")

    # Exclude the benchmark from portfolio asset selection.
    asset_prices = prices.drop(columns=[benchmark])

    returns = asset_prices.pct_change(
        fill_method=None
    )

    # Use common complete observations across all selected assets.
    returns = returns.dropna(how="any")

    if returns.empty or returns.shape[1] < 2:
        raise ValueError("Insufficient data for portfolio optimization.")

    return asset_prices, returns


def calculate_portfolio_metrics(
    weights,
    expected_returns,
    covariance_matrix,
    risk_free_rate
):
    """Calculate portfolio return, volatility and Sharpe ratio."""

    portfolio_return = np.dot(
        weights,
        expected_returns
    )

    portfolio_variance = np.dot(
        weights.T,
        np.dot(covariance_matrix, weights)
    )

    portfolio_volatility = np.sqrt(
        max(portfolio_variance, 0)
    )

    if portfolio_volatility > 0:
        sharpe_ratio = (
            portfolio_return - risk_free_rate
        ) / portfolio_volatility
    else:
        sharpe_ratio = np.nan

    return {
        "Return": portfolio_return,
        "Volatility": portfolio_volatility,
        "Sharpe Ratio": sharpe_ratio
    }


def prepare_optimization_data(returns):

    expected_returns = (
        returns.mean() * TRADING_DAYS
    )

    covariance_matrix = (
        returns.cov() * TRADING_DAYS
    )

    return expected_returns, covariance_matrix


def optimize_minimum_variance(
    expected_returns,
    covariance_matrix
):
    """Find the long-only minimum variance portfolio."""

    n_assets = len(expected_returns)

    initial_weights = np.ones(n_assets) / n_assets

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1
        }
    ]

    bounds = [(MIN_WEIGHT, MAX_WEIGHT) for _ in range(n_assets)]

    def objective(weights):
        variance = np.dot(
            weights.T,
            np.dot(covariance_matrix, weights)
        )

        return variance

    result = minimize(
        objective,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(
            f"Minimum variance optimization failed: {result.message}"
        )

    return result.x


def optimize_maximum_sharpe(
    expected_returns,
    covariance_matrix,
    risk_free_rate
):
    """Find the long-only maximum Sharpe ratio portfolio."""

    n_assets = len(expected_returns)

    initial_weights = np.ones(n_assets) / n_assets

    constraints = [
        {
            "type": "eq",
            "fun": lambda weights: np.sum(weights) - 1
        }
    ]

    bounds = [(MIN_WEIGHT, MAX_WEIGHT) for _ in range(n_assets)]

    def negative_sharpe(weights):

        metrics = calculate_portfolio_metrics(
            weights,
            expected_returns,
            covariance_matrix,
            risk_free_rate
        )

        if not np.isfinite(metrics["Sharpe Ratio"]):
            return 1e10

        return -metrics["Sharpe Ratio"]

    result = minimize(
        negative_sharpe,
        initial_weights,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12}
    )

    if not result.success:
        raise RuntimeError(
            f"Maximum Sharpe optimization failed: {result.message}"
        )

    return result.x


def generate_portfolio_report(
    expected_returns,
    covariance_matrix,
    risk_free_rate
):
    """Generate minimum variance and maximum Sharpe portfolios."""

    assets = expected_returns.index

    min_variance_weights = optimize_minimum_variance(
        expected_returns.values,
        covariance_matrix.values
    )

    max_sharpe_weights = optimize_maximum_sharpe(
        expected_returns.values,
        covariance_matrix.values,
        risk_free_rate
    )

    portfolios = {
        "Minimum Variance": min_variance_weights,
        "Maximum Sharpe": max_sharpe_weights
    }

    allocation = pd.DataFrame(
        portfolios,
        index=assets
    )

    metrics = {}

    for name, weights in portfolios.items():

        metrics[name] = calculate_portfolio_metrics(
            weights,
            expected_returns.values,
            covariance_matrix.values,
            risk_free_rate
        )

    metrics_df = pd.DataFrame(metrics).T

    return allocation, metrics_df

def generate_efficient_frontier(
    expected_returns,
    covariance_matrix,
    num_portfolios=50
):
    """Generate the long-only Markowitz efficient frontier."""

    n_assets = len(expected_returns)

    min_return = expected_returns.min()
    max_return = expected_returns.max()

    target_returns = np.linspace(
        min_return,
        max_return,
        num_portfolios
    )

    initial_weights = np.ones(n_assets) / n_assets

    bounds = [(MIN_WEIGHT, MAX_WEIGHT) for _ in range(n_assets)]

    frontier_results = []

    for target_return in target_returns:

        constraints = [
            {
                "type": "eq",
                "fun": lambda weights: np.sum(weights) - 1
            },
            {
                "type": "eq",
                "fun": lambda weights, target=target_return:
                    np.dot(weights, expected_returns) - target
            }
        ]

        def objective(weights):
            return np.dot(
                weights.T,
                np.dot(covariance_matrix, weights)
            )

        result = minimize(
            objective,
            initial_weights,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"maxiter": 1000, "ftol": 1e-12}
        )

        if result.success:

            volatility = np.sqrt(max(result.fun, 0))

            actual_return = np.dot(
                result.x,
                expected_returns
            )

            frontier_results.append({
                "Return": actual_return,
                "Volatility": volatility
            })

    frontier = pd.DataFrame(frontier_results)

    if frontier.empty:
        raise RuntimeError("Efficient frontier generation failed.")

    return frontier

def run_optimization(market):

    market = market.lower()

    print(f"\nOptimizing {market.upper()} portfolio...")

    _, returns = load_market_data(market)

    expected_returns, covariance_matrix = (
        prepare_optimization_data(returns)
    )

    risk_free_rate = RISK_FREE_RATES[market]

    allocation, metrics = generate_portfolio_report(
        expected_returns,
        covariance_matrix,
        risk_free_rate
    )

    output_dir = Path(
        f"data/processed/{market}/optimization"
    )

    frontier = generate_efficient_frontier(expected_returns.values, covariance_matrix.values)
    output_dir.mkdir(parents=True, exist_ok=True)

    allocation.to_csv(
        output_dir / "portfolio_allocations.csv"
    )

    metrics.to_csv(
        output_dir / "portfolio_metrics.csv"
    )

    frontier.to_csv(output_dir / "efficient_frontier.csv",index = False)

    print("\nPORTFOLIO ALLOCATIONS")
    print((allocation * 100).round(2))

    print("\nPORTFOLIO PERFORMANCE")
    print(metrics.round(4))

    print("\nResults saved to:", output_dir)

    return allocation, metrics, frontier

if __name__ == "__main__":

    nse_allocation, nse_metrics, nse_frontier = run_optimization("nse")

    us_allocation, us_metrics, us_frontier = run_optimization("us")