import numpy as np
import pandas as pd
from pathlib import Path

from portfolio_engine.config import BENCHMARKS

CONFIDENCE_LEVEL = 0.95


def calculate_var(returns, confidence=CONFIDENCE_LEVEL):
    """Calculate historical daily VaR as a positive loss percentage."""

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    returns = returns.dropna()

    if returns.empty:
        return np.nan

    percentile = 1 - confidence
    return max(0.0, -returns.quantile(percentile))


def calculate_cvar(returns, confidence=CONFIDENCE_LEVEL):
    """Calculate historical CVaR / Expected Shortfall."""

    if not 0 < confidence < 1:
        raise ValueError("Confidence must be between 0 and 1.")

    returns = returns.dropna()

    if returns.empty:
        return np.nan

    percentile = 1 - confidence
    var_threshold = returns.quantile(percentile)

    tail_returns = returns[returns <= var_threshold]

    if tail_returns.empty:
        return np.nan

    return max(0.0, -tail_returns.mean())


def calculate_max_drawdown(prices):
    """Calculate maximum drawdown as a negative percentage."""

    prices = prices.dropna()

    if prices.empty:
        return np.nan

    running_peak = prices.cummax()
    drawdown = prices / running_peak - 1

    return drawdown.min()


def calculate_beta(asset_returns, benchmark_returns):
    """Calculate asset beta relative to benchmark returns."""

    aligned = pd.concat(
        [asset_returns, benchmark_returns],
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

    return asset.cov(benchmark) / benchmark_variance


def calculate_risk_metrics(prices, returns, benchmark):
    """Calculate risk metrics for each asset."""

    if benchmark not in returns.columns:
        raise ValueError(f"Benchmark {benchmark} not found in returns.")

    benchmark_returns = returns[benchmark]

    results = {}

    for asset in prices.columns:

        asset_returns = returns[asset]

        results[asset] = {
            "Daily VaR 95%": calculate_var(asset_returns),
            "Daily CVaR 95%": calculate_cvar(asset_returns),
            "Maximum Drawdown": calculate_max_drawdown(prices[asset]),
            "Beta": calculate_beta(
                asset_returns,
                benchmark_returns
            )
        }

    return pd.DataFrame.from_dict(results, orient="index")


def run_risk_analysis(market):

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
    )

    prices = prices.sort_index()

    returns = prices.pct_change(fill_method=None).dropna(how="all")

    benchmark = BENCHMARKS[market]

    risk_report = calculate_risk_metrics(
        prices,
        returns,
        benchmark
    )

    output_dir = Path(f"data/processed/{market}/risk")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "risk_report.csv"
    risk_report.to_csv(output_path)

    print(f"\n{market.upper()} RISK REPORT")
    print(risk_report.round(4))

    print("\nReport saved to:", output_path)

    return risk_report


if __name__ == "__main__":

    nse_report = run_risk_analysis("nse")
    us_report = run_risk_analysis("us")