import pandas as pd
import numpy as np
from pathlib import Path


TRADING_DAYS = 252
ROLLING_WINDOW = 30


def calculate_daily_returns(prices):
    """Calculate daily percentage returns."""

    returns = prices.pct_change(fill_method=None)

    # Remove the first row because it has no previous-day price.
    returns = returns.dropna(how="all")

    return returns


def calculate_cumulative_returns(returns):
    """Calculate compounded cumulative returns."""

    return (1 + returns).prod() - 1


def calculate_annualized_volatility(returns):
    """Calculate annualized standard deviation of returns."""

    return returns.std() * np.sqrt(TRADING_DAYS)


def calculate_annualized_returns(returns):
    """Calculate annualized arithmetic mean returns."""

    return returns.mean() * TRADING_DAYS


def calculate_covariance_matrix(returns):
    """Calculate annualized covariance matrix."""

    return returns.cov() * TRADING_DAYS


def calculate_correlation_matrix(returns):
    """Calculate correlation between asset returns."""

    return returns.corr()


def calculate_rolling_volatility(returns):
    """Calculate annualized rolling volatility."""

    rolling_volatility = (
        returns
        .rolling(window=ROLLING_WINDOW)
        .std()
        * np.sqrt(TRADING_DAYS)
    )

    return rolling_volatility


def generate_summary_statistics(prices, returns):
    """Generate descriptive financial statistics."""

    summary = pd.DataFrame(index=prices.columns)

    summary["Initial Price"] = prices.iloc[0]
    summary["Latest Price"] = prices.iloc[-1]

    summary["Cumulative Return"] = calculate_cumulative_returns(
        returns
    )

    summary["Annualized Return"] = calculate_annualized_returns(
        returns
    )

    summary["Annualized Volatility"] = calculate_annualized_volatility(
        returns
    )

    summary["Mean Daily Return"] = returns.mean()
    summary["Daily Return Std"] = returns.std()

    return summary


def run_statistics(market):

    market = market.lower()

    if market not in ["nse", "us"]:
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

    print(f"\nCalculating statistics for {market.upper()}...")

    returns = calculate_daily_returns(prices)

    cumulative_returns = calculate_cumulative_returns(returns)
    annualized_returns = calculate_annualized_returns(returns)
    annualized_volatility = calculate_annualized_volatility(returns)

    covariance = calculate_covariance_matrix(returns)
    correlation = calculate_correlation_matrix(returns)
    rolling_volatility = calculate_rolling_volatility(returns)

    summary = generate_summary_statistics(prices, returns)

    # Save all outputs
    output_dir = Path(f"data/processed/{market}/statistics")
    output_dir.mkdir(parents=True, exist_ok=True)

    returns.to_csv(output_dir / "daily_returns.csv")
    covariance.to_csv(output_dir / "covariance_matrix.csv")
    correlation.to_csv(output_dir / "correlation_matrix.csv")
    rolling_volatility.to_csv(output_dir / "rolling_volatility.csv")
    summary.to_csv(output_dir / "summary_statistics.csv")

    print("\nCumulative Returns:")
    print(cumulative_returns.round(4))

    print("\nAnnualized Returns:")
    print(annualized_returns.round(4))

    print("\nAnnualized Volatility:")
    print(annualized_volatility.round(4))

    print("\nSummary Statistics:")
    print(summary.round(4))

    print("\nStatistical outputs saved to:", output_dir)

    return {
        "prices": prices,
        "returns": returns,
        "covariance": covariance,
        "correlation": correlation,
        "rolling_volatility": rolling_volatility,
        "summary": summary
    }


if __name__ == "__main__":

    nse_results = run_statistics("nse")
    us_results = run_statistics("us")