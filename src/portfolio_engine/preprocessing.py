import pandas as pd
from pathlib import Path


def load_price_data(market):
    """Load raw market price data."""

    market = market.lower()

    if market not in ["nse", "us"]:
        raise ValueError("Market must be 'nse' or 'us'.")

    file_path = Path(f"data/raw/{market}/market_prices.csv")

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    prices = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    return prices


def preprocess_prices(prices):
    """Clean and validate market price data."""

    prices = prices.copy()

    # Sort dates chronologically
    prices = prices.sort_index()

    # Remove duplicate dates
    prices = prices[~prices.index.duplicated(keep="last")]

    # Convert all columns to numeric values
    prices = prices.apply(pd.to_numeric, errors="coerce")

    # Replace infinite values with NaN
    prices = prices.replace([float("inf"), float("-inf")], pd.NA)

    # Remove columns containing only missing values
    prices = prices.dropna(axis=1, how="all")

    # Remove rows containing only missing values
    prices = prices.dropna(axis=0, how="all")

    # Forward-fill missing prices
    prices = prices.ffill()

    # Remove rows that still contain missing values
    prices = prices.dropna(axis=0, how="any")

    # Validate positive prices
    if (prices <= 0).any().any():
        raise ValueError("Dataset contains zero or negative prices.")

    return prices


def save_processed_data(prices, market):
    """Save cleaned prices."""

    output_dir = Path(f"data/processed/{market}")
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "cleaned_prices.csv"

    prices.to_csv(output_path)

    print(f"Processed dataset saved: {output_path}")


def run_preprocessing(market):
    """Execute the complete preprocessing pipeline."""

    print(f"\nProcessing {market.upper()} market...")

    raw_prices = load_price_data(market)

    cleaned_prices = preprocess_prices(raw_prices)

    save_processed_data(cleaned_prices, market)

    print("Original shape:", raw_prices.shape)
    print("Processed shape:", cleaned_prices.shape)
    print("Remaining missing values:", cleaned_prices.isna().sum().sum())

    return cleaned_prices


if __name__ == "__main__":

    nse_prices = run_preprocessing("nse")
    us_prices = run_preprocessing("us")