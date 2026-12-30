import numpy as np
import pandas as pd
from pathlib import Path

from portfolio_engine.config import BENCHMARKS

TRADING_DAYS = 252

# Configurable annual risk-free rate assumptions
RISK_FREE_RATES = {
    "nse": 0.06,
    "us": 0.04
}


def calculate_cagr(prices):
    """Calculate compound annual growth rate."""

    prices = prices.dropna()

    if len(prices) < 2:
        return np.nan

    elapsed_days = (prices.index[-1] - prices.index[0]).days

    if elapsed_days <= 0 or prices.iloc[0] <= 0:
        return np.nan

    years = elapsed_days / 365.25

    return (prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1


def calculate_sharpe_ratio(returns, risk_free_rate):
    """Calculate annualized Sharpe ratio."""

    daily_rf = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1

    excess_returns = returns.dropna() - daily_rf

    if len(excess_returns) < 2:
        return np.nan

    volatility = excess_returns.std(ddof=1)

    if volatility == 0:
        return np.nan

    return (
        excess_returns.mean()
        / volatility
        * np.sqrt(TRADING_DAYS)
    )


def calculate_sortino_ratio(returns, risk_free_rate):
    """Calculate annualized Sortino ratio."""

    daily_rf = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1

    excess_returns = returns.dropna() - daily_rf

    if excess_returns.empty:
        return np.nan

    downside_returns = np.minimum(
        excess_returns.to_numpy(),
        0
    )

    downside_deviation = np.sqrt(
        np.mean(downside_returns ** 2)
    )

    if downside_deviation == 0:
        return np.nan

    return (
        excess_returns.mean()
        / downside_deviation
        * np.sqrt(TRADING_DAYS)
    )


def calculate_treynor_ratio(returns, benchmark_returns, risk_free_rate):
    """Calculate annualized Treynor ratio."""

    aligned = pd.concat(
        [returns, benchmark_returns],
        axis=1,
        join="inner"
    ).dropna()

    if len(aligned) < 2:
        return np.nan

    asset = aligned.iloc[:, 0]
    benchmark = aligned.iloc[:, 1]

    benchmark_variance = benchmark.var()

    if benchmark_variance == 0:
        return np.nan

    beta = asset.cov(benchmark) / benchmark_variance

    if np.isclose(beta, 0):
        return np.nan

    daily_rf = (1 + risk_free_rate) ** (1 / TRADING_DAYS) - 1

    annualized_excess_return = (
        (asset.mean() - daily_rf) * TRADING_DAYS
    )

    return annualized_excess_return / beta


def calculate_annualized_return(returns):
    """Calculate annualized arithmetic mean return."""

    return returns.mean() * TRADING_DAYS


def calculate_performance_report(prices, returns, market):

    benchmark = BENCHMARKS[market]
    risk_free_rate = RISK_FREE_RATES[market]

    if benchmark not in returns.columns:
        raise ValueError(f"Benchmark {benchmark} not found.")

    benchmark_returns = returns[benchmark]

    results = {}

    for asset in prices.columns:

        asset_returns = returns[asset].dropna()

        annualized_return = calculate_annualized_return(
            asset_returns
        )

        aligned = pd.concat(
            [asset_returns, benchmark_returns],
            axis=1,
            join="inner"
        ).dropna()

        if len(aligned) >= 2:
            beta = (
                aligned.iloc[:, 0].cov(aligned.iloc[:, 1])
                / aligned.iloc[:, 1].var()
            )

            benchmark_annualized_return = (
                aligned.iloc[:, 1].mean() * TRADING_DAYS
            )

            active_return = (
                aligned.iloc[:, 0].mean()
                - aligned.iloc[:, 1].mean()
            ) * TRADING_DAYS

            tracking_error = (
                aligned.iloc[:, 0] - aligned.iloc[:, 1]
            ).std() * np.sqrt(TRADING_DAYS)

            information_ratio = (
                active_return / tracking_error
                if tracking_error > 0 else np.nan
            )

        else:
            beta = np.nan
            benchmark_annualized_return = np.nan
            active_return = np.nan
            tracking_error = np.nan
            information_ratio = np.nan

        results[asset] = {
            "CAGR": calculate_cagr(prices[asset]),
            "Annualized Return": annualized_return,
            "Sharpe Ratio": calculate_sharpe_ratio(
                asset_returns, risk_free_rate
            ),
            "Sortino Ratio": calculate_sortino_ratio(
                asset_returns, risk_free_rate
            ),
            "Treynor Ratio": calculate_treynor_ratio(
                asset_returns,
                benchmark_returns,
                risk_free_rate
            ),
            "Beta": beta,
            "Benchmark Return": benchmark_annualized_return,
            "Active Return": active_return,
            "Tracking Error": tracking_error,
            "Information Ratio": information_ratio
        }

    return pd.DataFrame.from_dict(results, orient="index")


def run_performance_analysis(market):

    market = market.lower()

    if market not in BENCHMARKS:
        raise ValueError("Market must be 'nse' or 'us'.")

    input_path = Path(
        f"data/processed/{market}/cleaned_prices.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    prices = pd.read_csv(
        input_path,
        index_col=0,
        parse_dates=True
    ).sort_index()

    returns = prices.pct_change(fill_method=None).dropna(how="all")

    report = calculate_performance_report(
        prices,
        returns,
        market
    )

    output_dir = Path(
        f"data/processed/{market}/performance"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "performance_report.csv"

    report.to_csv(output_path)

    print(f"\n{market.upper()} PERFORMANCE REPORT")
    print(report.round(4))

    print("\nSaved report:", output_path)

    return report


if __name__ == "__main__":

    nse_report = run_performance_analysis("nse")
    us_report = run_performance_analysis("us")