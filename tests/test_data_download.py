import pandas as pd

from pathlib import Path


def validate_market_data(market):

    file_path = Path(
        f"data/raw/{market}/market_prices.csv"
    )

    assert file_path.exists(), "Data file missing!"

    data = pd.read_csv(
        file_path,
        index_col=0,
        parse_dates=True
    )

    print(f"\n{market.upper()} DATA VALIDATION")

    print("Shape:", data.shape)
    print("Missing values:\n", data.isnull().sum())
    print("Duplicate dates:", data.index.duplicated().sum())

    assert not data.empty
    assert data.index.is_monotonic_increasing
    assert not data.index.duplicated().any()

    print("Basic validation passed.")

    return data


if __name__ == "__main__":

    nse = validate_market_data("nse")
    us = validate_market_data("us")