import os
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

PIPELINE_MODULES = [
    "data_loader.py",
    "preprocessing.py",
    "statistics.py",
    "risk.py",
    "performance.py",
    "optimization.py",
    "simulation.py",
    "backtesting.py",
]


def run_pipeline():
    env = os.environ.copy()

    existing_path = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        str(SRC_PATH)
        if not existing_path
        else str(SRC_PATH) + os.pathsep + existing_path
    )

    for module in PIPELINE_MODULES:
        script_path = (
            SRC_PATH / "portfolio_engine" / module
        )

        print(f"\nRunning: {module}")

        subprocess.run(
            [sys.executable, str(script_path)],
            cwd=PROJECT_ROOT,
            env=env,
            check=True,
        )

    print("\nPipeline completed successfully!")


if __name__ == "__main__":
    run_pipeline()