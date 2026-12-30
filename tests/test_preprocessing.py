import pandas as pd
from pathlib import Path

EXPECTED_ASSETS = {
    "nse": [
        "RELIANCE.NS", "TCS.NS", "INFY.NS",
        "HDFCBANK.NS", "ICICIBANK.NS", "SBIN.NS",
        "ITC.NS", "SUNPHARMA.NS", "LT.NS",
        "MARUTI.NS", "^NSEI"
    ],
    "us": [
        "AAPL", "MSFT", "NVDA", "GOOGL",
        "AMZN", "META", "JPM", "TSLA",
        "AVGO", "WMT", "^GSPC"
    ]
}


def validate_processed_data(market):
    path = Path(
        f"data/processed/{market}/cleaned_prices.csv"
    )

    assert path.exists(), f"{market} processed file missing!"

    data = pd.read_csv(
        path,
        index_col=0,
        parse_dates=True
    )

    assert not data.empty, "Dataset is empty."
    assert data.index.is_monotonic_increasing
    assert not data.index.duplicated().any()
    assert not data.isnull().any().any()
    assert data.select_dtypes(include="number").shape[1] == data.shape[1]
    assert (data > 0).all().all()

    missing_assets = set(EXPECTED_ASSETS[market]) - set(data.columns)

    print(f"\n{market.upper()} VALIDATION")
    print("Shape:", data.shape)
    print("Date range:", data.index.min(), "to", data.index.max())
    print("Missing values:", data.isnull().sum().sum())
    print("Missing assets:", missing_assets)

    assert not missing_assets, f"Missing assets: {missing_assets}"

    print("All validation checks passed!")


if __name__ == "__main__":
    validate_processed_data("nse")
    validate_processed_data("us")