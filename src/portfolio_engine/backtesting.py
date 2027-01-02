import numpy as np
import pandas as pd

from pathlib import Path
from portfolio_engine.config import BENCHMARKS


TRADING_DAYS = 252
TRAINING_END = "2024-12-31"
TESTING_START = "2025-01-01"

INITIAL_INVESTMENT = 100_000


def load_backtesting_data(market):

    market = market.lower()

    prices = pd.read_csv(
        f"data/processed/{market}/cleaned_prices.csv",
        index_col=0,
        parse_dates=True
    ).sort_index()

    benchmark = BENCHMARKS[market]

    asset_prices = prices.drop(columns=[benchmark])

    returns = asset_prices.pct_change(
        fill_method=None
    ).dropna(how="any")

    benchmark_returns = (
        prices[benchmark]
        .pct_change(fill_method=None)
        .dropna()
    )

    return returns, benchmark_returns


def calculate_weights(training_returns, portfolio_type):

    from portfolio_engine.optimization import (
        prepare_optimization_data,
        optimize_minimum_variance,
        optimize_maximum_sharpe,
        RISK_FREE_RATES
    )

    expected_returns, covariance = (
        prepare_optimization_data(training_returns)
    )

    if portfolio_type == "Minimum Variance":

        weights = optimize_minimum_variance(
            expected_returns.values,
            covariance.values
        )

    elif portfolio_type == "Maximum Sharpe":

        weights = optimize_maximum_sharpe(
            expected_returns.values,
            covariance.values,
            RISK_FREE_RATES[
                "nse" if training_returns.columns[0].endswith(".NS") else "us"
            ]
        )

    else:
        raise ValueError("Invalid portfolio type.")

    return pd.Series(
        weights,
        index=training_returns.columns
    )


def calculate_backtest_metrics(portfolio_returns):

    cumulative_returns = (
        1 + portfolio_returns
    ).cumprod()

    total_return = cumulative_returns.iloc[-1] - 1

    years = len(portfolio_returns) / TRADING_DAYS

    cagr = (
        cumulative_returns.iloc[-1] ** (1 / years)
    ) - 1

    volatility = (
        portfolio_returns.std() * np.sqrt(TRADING_DAYS)
    )

    sharpe = (
        portfolio_returns.mean() /
        portfolio_returns.std()
    ) * np.sqrt(TRADING_DAYS)

    drawdown = (
        cumulative_returns /
        cumulative_returns.cummax()
    ) - 1

    max_drawdown = drawdown.min()

    return {
        "Total Return": total_return,
        "CAGR": cagr,
        "Annualized Volatility": volatility,
        "Sharpe Ratio": sharpe,
        "Maximum Drawdown": max_drawdown
    }


def run_backtest(market):

    market = market.lower()

    print(f"\nRunning backtest for {market.upper()}")

    returns, benchmark_returns = load_backtesting_data(
        market
    )

    training_returns = returns.loc[:TRAINING_END]

    testing_returns = returns.loc[TESTING_START:]

    testing_returns = testing_returns.dropna(how="any")

    benchmark_returns = benchmark_returns.reindex(
        testing_returns.index
    ).dropna()

    testing_returns = testing_returns.loc[
        benchmark_returns.index
    ]

    results = {}
    equity_curves = pd.DataFrame(index=testing_returns.index)

    for portfolio_type in [
        "Minimum Variance",
        "Maximum Sharpe"
    ]:

        weights = calculate_weights(
            training_returns,
            portfolio_type
        )

        portfolio_returns = testing_returns.dot(weights)

        results[portfolio_type] = (
            calculate_backtest_metrics(portfolio_returns)
        )

        equity_curves[portfolio_type] = (
            INITIAL_INVESTMENT *
            (1 + portfolio_returns).cumprod()
        )

    results["Benchmark"] = calculate_backtest_metrics(
        benchmark_returns
    )

    equity_curves["Benchmark"] = (
        INITIAL_INVESTMENT *
        (1 + benchmark_returns).cumprod()
    )

    metrics = pd.DataFrame(results).T

    output_dir = Path(
        f"data/processed/{market}/backtesting"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    metrics.to_csv(
        output_dir / "backtest_metrics.csv"
    )

    equity_curves.to_csv(
        output_dir / "equity_curves.csv"
    )

    print("\nBACKTEST RESULTS")
    print(metrics.round(4))

    print("\nResults saved to:", output_dir)

    return metrics, equity_curves


if __name__ == "__main__":

    run_backtest("nse")
    run_backtest("us")