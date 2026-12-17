"""Central configuration for VolParity: Multi-Asset Volatility Forecasting & ML Risk-Parity Engine."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"

RAW_DATA_PATH = DATA_RAW_DIR / "market_data.csv"
MULTI_ASSET_RAW_PATH = DATA_RAW_DIR / "multi_asset_data.csv"
FEATURES_PATH = DATA_PROCESSED_DIR / "features.csv"
EDA_SUMMARY_PATH = DATA_PROCESSED_DIR / "eda_summary.json"
MODEL_RESULTS_PATH = DATA_PROCESSED_DIR / "model_results.json"
PHASE2_RESULTS_PATH = DATA_PROCESSED_DIR / "phase2_results.json"

# Phase 1 core tickers
TICKERS = {
    "SPY": "SPDR S&P 500 ETF Trust (Primary Target)",
    "^VIX": "CBOE Volatility Index (1-Month Implied Volatility)",
    "^TNX": "US 10-Year Treasury Yield (%)",
    "QQQ": "Invesco QQQ Trust (Nasdaq-100 ETF)",
    "GLD": "SPDR Gold Shares (Safe-Haven Asset)",
}

# Phase 2 expanded multi-asset portfolio & market stress indicators
PORTFOLIO_ASSETS = {
    "SPY": "U.S. Large-Cap Equities (S&P 500)",
    "QQQ": "U.S. Tech / Growth Equities (Nasdaq-100)",
    "IWM": "U.S. Small-Cap Equities (Russell 2000)",
    "TLT": "U.S. Long-Term Treasury Bonds (20+ Yr)",
    "GLD": "Gold Bullion ETF (Inflation / Crisis Hedge)",
}

STRESS_TICKERS = {
    "^VIX": "CBOE 30-Day Implied Volatility Index",
    "^VIX3M": "CBOE 3-Month Implied Volatility Index (Term Structure)",
    "^TNX": "US 10-Year Treasury Yield (%)",
    "HYG": "iShares High-Yield Corporate Bond ETF (Credit Risk)",
    "LQD": "iShares Investment-Grade Corporate Bond ETF (Credit Benchmark)",
}

# Fixed 10-year historical window for full reproducibility (2016-2025)
START_DATE = "2016-01-01"
END_DATE = "2026-01-01"  # Exclusive in yfinance -> covers through end of Dec 2025

# Strict chronological splits (zero lookahead)
TRAIN_END = "2022-12-31"       # ~7 years (includes 2018 vol shock, 2020 COVID crash, 2022 bear market)
VAL_END = "2024-06-30"         # 1.5 years (2023-2024 AI bull rally & rate plateau)
# Test set: 2024-07-01 through 2025-12-31 (1.5 years held-out out-of-sample evaluation)

RANDOM_STATE = 42
TRADING_DAYS_PER_YEAR = 252
VOL_HORIZON = 5  # 5-trading-day (1-week) forward realized volatility horizon
