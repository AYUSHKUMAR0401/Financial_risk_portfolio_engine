import numpy as np
import pandas as pd
from pathlib import Path

from portfolio_engine.config import BENCHMARKS


def validate_risk_report(market):

    path = Path(f"data/processed/{market}/risk/risk_report.csv")

    assert path.exists(), f"{market} risk report missing!"

    report = pd.read_csv(path, index_col=0)

    required_columns = [
        "Daily VaR 95%",
        "Daily CVaR 95%",
        "Maximum Drawdown",
        "Beta"
    ]

    assert all(col in report.columns for col in required_columns)
    assert not report.empty

    # VaR and CVaR must be non-negative
    assert (report["Daily VaR 95%"] >= 0).all()
    assert (report["Daily CVaR 95%"] >= 0).all()

    # Maximum drawdown cannot be positive
    assert (report["Maximum Drawdown"] <= 0).all()

    # All available metric values must be finite
    values = report[required_columns].to_numpy(dtype=float)
    assert np.isfinite(values).all()

    # Benchmark beta should approximately equal 1
    benchmark = BENCHMARKS[market]
    assert benchmark in report.index

    benchmark_beta = report.loc[benchmark, "Beta"]
    assert np.isclose(np.asarray(benchmark_beta, dtype=float), 1.0, atol=1e-6)

    print(f"\n{market.upper()} RISK VALIDATION")
    print("Assets tested:", len(report))
    print("Benchmark beta:", benchmark_beta)
    print("All risk validation checks passed!")


if __name__ == "__main__":
    validate_risk_report("nse")
    validate_risk_report("us")