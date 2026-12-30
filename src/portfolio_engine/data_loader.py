import yfinance as yf
import pandas as pd

from pathlib import Path

from portfolio_engine.config import (
    NSE_STOCKS,
    US_STOCKS,
    BENCHMARKS,
    START_DATE
)


def download_market_data(market):

    market = market.lower()

    if market == "nse":
        stocks = NSE_STOCKS
        benchmark = BENCHMARKS["nse"]

    elif market == "us":
        stocks = US_STOCKS
        benchmark = BENCHMARKS["us"]

    else:
        raise ValueError("Market must be 'nse' or 'us'")

    tickers = stocks + [benchmark]

    print(f"Downloading {market.upper()} market data...")

    data = yf.download(
        tickers=tickers,
        start=START_DATE,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True
    )

    if data is None or data.empty:
        raise ValueError("No market data received.")

    # Extract adjusted closing prices
    prices = data["Close"]

    # Ensure consistent structure
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()

    prices = prices.sort_index()

    prices = prices.loc[
        ~prices.index.duplicated(keep="last")
    ]

    # Save raw data
    output_dir = Path(f"data/raw/{market}")
    output_dir.mkdir(parents=True, exist_ok=True)

    prices.to_csv(output_dir / "market_prices.csv")

    print("Download completed.")
    print("Dataset shape:", prices.shape)

    return prices


if __name__ == "__main__":

    nse_data = download_market_data("nse")
    us_data = download_market_data("us")

    print("\nNSE preview:")
    print(nse_data.head())

    print("\nUS preview:")
    print(us_data.head())