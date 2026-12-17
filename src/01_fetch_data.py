"""Step 1: Acquire real-world financial market data via Yahoo Finance (yfinance).

Downloads 10 years of daily OHLCV market data for our 5-asset portfolio universe
(SPY, QQQ, IWM, TLT, GLD) and cross-market risk/macro/credit indicators
(^VIX, ^VIX3M, ^TNX, HYG, LQD), audits missingness and schema integrity, and
saves both:
  - data/raw/market_data.csv       (Phase 1 core SPY + macro dataset)
  - data/raw/multi_asset_data.csv  (Phase 2 full multi-asset OHLCV + stress indicators)
"""

import json
import sys
from pathlib import Path

import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    END_DATE,
    MULTI_ASSET_RAW_PATH,
    PORTFOLIO_ASSETS,
    RAW_DATA_PATH,
    START_DATE,
    STRESS_TICKERS,
)


def _download_ticker(ticker: str, desc: str) -> pd.DataFrame:
    print(f"  Fetching {ticker:7s} - {desc}")
    df = yf.download(
        ticker,
        start=START_DATE,
        end=END_DATE,
        auto_adjust=True,
        progress=False,
    )
    if df.empty:
        raise RuntimeError(f"Failed to download data for {ticker}.")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.index.name = "Date"
    return df


def fetch_market_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download historical daily data for all portfolio assets and stress indicators."""
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Downloading real-world market data ({START_DATE} to {END_DATE})...")
    all_tickers = {**PORTFOLIO_ASSETS, **STRESS_TICKERS}
    frames = {t: _download_ticker(t, desc) for t, desc in all_tickers.items()}

    # Anchor trading calendar on SPY
    spy_idx = frames["SPY"].sort_index().index

    # 1. Phase 1 core dataset (backward-compatible schema)
    spy = frames["SPY"][["Open", "High", "Low", "Close", "Volume"]].reindex(spy_idx).copy()
    spy.columns = ["SPY_Open", "SPY_High", "SPY_Low", "SPY_Close", "SPY_Volume"]
    core = spy.copy()
    core["VIX_Close"] = frames["^VIX"]["Close"].reindex(spy_idx)
    core["TNX_Close"] = frames["^TNX"]["Close"].reindex(spy_idx)
    core["QQQ_Close"] = frames["QQQ"]["Close"].reindex(spy_idx)
    core["GLD_Close"] = frames["GLD"]["Close"].reindex(spy_idx)
    core.to_csv(RAW_DATA_PATH, index=True)

    # 2. Phase 2 expanded multi-asset + credit/VIX-term-structure dataset
    multi = pd.DataFrame(index=spy_idx)
    for asset in PORTFOLIO_ASSETS:
        adf = frames[asset][["Open", "High", "Low", "Close", "Volume"]].reindex(spy_idx)
        for col in ["Open", "High", "Low", "Close", "Volume"]:
            multi[f"{asset}_{col}"] = adf[col]

    multi["VIX_Close"] = frames["^VIX"]["Close"].reindex(spy_idx)
    multi["VIX3M_Close"] = frames["^VIX3M"]["Close"].reindex(spy_idx)
    multi["TNX_Close"] = frames["^TNX"]["Close"].reindex(spy_idx)
    multi["HYG_Close"] = frames["HYG"]["Close"].reindex(spy_idx)
    multi["LQD_Close"] = frames["LQD"]["Close"].reindex(spy_idx)
    multi = multi.sort_index()
    multi.to_csv(MULTI_ASSET_RAW_PATH, index=True)

    # Audit summary
    missing_core = core.isna().sum().to_dict()
    missing_multi = {k: int(v) for k, v in multi.isna().sum().to_dict().items() if v > 0}
    audit = {
        "source": "Yahoo Finance (yfinance)",
        "start_date_actual": str(multi.index.min().date()),
        "end_date_actual": str(multi.index.max().date()),
        "n_rows": int(len(multi)),
        "core_columns": list(core.columns),
        "multi_asset_n_columns": int(multi.shape[1]),
        "missing_values_core": {k: int(v) for k, v in missing_core.items()},
        "missing_values_multi_nonzero": missing_multi,
        "duplicate_dates": int(multi.index.duplicated().sum()),
    }

    with open(DATA_PROCESSED_DIR / "raw_audit.json", "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    print(f"\nSaved core dataset to {RAW_DATA_PATH} ({len(core)} rows x {core.shape[1]} cols)")
    print(f"Saved multi-asset dataset to {MULTI_ASSET_RAW_PATH} ({len(multi)} rows x {multi.shape[1]} cols)")
    print(f"Date range: {audit['start_date_actual']} to {audit['end_date_actual']}")
    print(f"Non-zero missing values (multi-asset): {missing_multi if missing_multi else 'None'}")
    return core, multi


if __name__ == "__main__":
    fetch_market_data()
