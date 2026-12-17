"""Single entry-point runner for the end-to-end Finance Data Science pipeline.

Usage:
    # Run full Phase 1 + Phase 2 pipeline using cached local datasets (offline, deterministic):
    .venv\\Scripts\\python.exe run_pipeline.py

    # Re-download fresh 10-ticker data from Yahoo Finance before running the pipeline:
    .venv\\Scripts\\python.exe run_pipeline.py --fetch
"""

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def run_step(script_rel: str) -> None:
    script_path = PROJECT_ROOT / script_rel
    print(f"\n{'#' * 76}\n# Running {script_rel}\n{'#' * 76}")
    result = subprocess.run([sys.executable, str(script_path)], check=False)
    if result.returncode != 0:
        raise SystemExit(f"Step failed: {script_rel} (exit code {result.returncode})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run VolParity: Multi-Asset Volatility Forecasting & ML Risk-Parity Pipeline")
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Re-download raw market data from Yahoo Finance before running analysis.",
    )
    args = parser.parse_args()

    raw_csv = PROJECT_ROOT / "data" / "raw" / "market_data.csv"
    multi_csv = PROJECT_ROOT / "data" / "raw" / "multi_asset_data.csv"
    if args.fetch or not raw_csv.exists() or not multi_csv.exists():
        run_step("src/01_fetch_data.py")
    else:
        print(f"Using cached datasets in {raw_csv.parent} (pass --fetch to refresh from Yahoo Finance).")

    for step in [
        "src/02_eda_diagnostics.py",
        "src/03_feature_engineering.py",
        "src/04_train_evaluate.py",
        "src/05_visualize_results.py",
        "src/07_multi_asset_blend_risk_parity.py",
        "src/08_visualize_phase2.py",
        "src/06_generate_report.py",
    ]:
        run_step(step)

    print("\nFull Phase 1 + Phase 2 pipeline completed successfully! See REPORT.md and outputs/figures/.")


if __name__ == "__main__":
    main()
