import numpy as np
import pandas as pd
from pathlib import Path

from portfolio_engine.config import BENCHMARKS


def validate_performance_report(market):

    path = Path(
        f"data/processed/{market}/performance/performance_report.csv"
    )

    assert path.exists(), "Performance report missing!"

    report = pd.read_csv(path, index_col=0)

    required_columns = [
        "CAGR",
        "Annualized Return",
        "Sharpe Ratio",
        "Sortino Ratio",
        "Treynor Ratio",
        "Beta",
        "Benchmark Return",
        "Active Return",
        "Tracking Error",
        "Information Ratio"
    ]

    assert not report.empty
    assert all(column in report.columns for column in required_columns)

    # CAGR should be finite for every asset
    assert np.isfinite(report["CAGR"]).all()

    # Beta should be approximately 1 for the benchmark
    benchmark = BENCHMARKS[market]

    assert benchmark in report.index

    benchmark_beta = report.loc[benchmark, "Beta"]

    assert np.isclose(np.asarray(benchmark_beta, dtype=float), 1.0, atol=1e-6)

    # Tracking error cannot be negative
    assert (report["Tracking Error"].dropna() >= 0).all()

    # Information ratio should be finite where available
    assert np.isfinite(
        report["Information Ratio"].dropna()
    ).all()

    print(f"\n{market.upper()} PERFORMANCE VALIDATION")
    print("Assets tested:", len(report))
    print("Benchmark beta:", benchmark_beta)
    print("All validation checks passed!")


if __name__ == "__main__":

    validate_performance_report("nse")
    validate_performance_report("us")