import numpy as np
import pandas as pd
from pathlib import Path


def validate_statistics(market):

    base = Path(f"data/processed/{market}/statistics")

    returns = pd.read_csv(
        base / "daily_returns.csv",
        index_col=0,
        parse_dates=True
    )

    covariance = pd.read_csv(
        base / "covariance_matrix.csv",
        index_col=0
    )

    correlation = pd.read_csv(
        base / "correlation_matrix.csv",
        index_col=0
    )

    rolling = pd.read_csv(
        base / "rolling_volatility.csv",
        index_col=0,
        parse_dates=True
    )

    summary = pd.read_csv(
        base / "summary_statistics.csv",
        index_col=0
    )

    # 1. Check datasets
    assert not returns.empty
    assert not covariance.empty
    assert not correlation.empty
    assert not summary.empty

    # 2. Check missing and infinite values
    assert np.isfinite(returns.to_numpy()).all()

    # 3. Check correlation matrix range
    assert correlation.max().max() <= 1.000001
    assert correlation.min().min() >= -1.000001

    # 4. Check correlation diagonal
    diagonal = np.diag(correlation.to_numpy())
    assert np.allclose(diagonal, 1.0)

    # 5. Check covariance symmetry
    assert np.allclose(
        covariance.to_numpy(),
        covariance.to_numpy().T,
        atol=1e-8
    )

    # 6. Check positive volatility
    assert (summary["Annualized Volatility"] >= 0).all()

    # 7. Check rolling volatility
    assert rolling.notna().any().any()
    assert np.isfinite(
        rolling.dropna(how="all").to_numpy()
    ).all()

    print(f"\n{market.upper()} STATISTICAL VALIDATION")
    print("Returns shape:", returns.shape)
    print("Correlation shape:", correlation.shape)
    print("Covariance shape:", covariance.shape)
    print("Rolling volatility shape:", rolling.shape)
    print("All statistical checks passed!")


if __name__ == "__main__":
    validate_statistics("nse")
    validate_statistics("us")