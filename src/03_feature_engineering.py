"""Step 3: Leak-Free Financial Feature Engineering & Chronological Dataset Construction.

Constructs strictly causal technical, volatility (HAR-RV, Parkinson, leverage effect),
volume, and cross-market macro features using only information available at market
close on day t, paired with strictly future targets:
  - Task A: Next-day (t+1) SPY log return & reconstructed next-day close price
  - Task B: Forward 5-day (t+1..t+5) annualized realized volatility (%)
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR,
    FEATURES_PATH,
    RAW_DATA_PATH,
    TRADING_DAYS_PER_YEAR,
    TRAIN_END,
    VAL_END,
    VOL_HORIZON,
)


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Compute Wilder-style exponential Relative Strength Index (RSI)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features() -> pd.DataFrame:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(RAW_DATA_PATH, parse_dates=["Date"], index_col="Date").sort_index()

    df = pd.DataFrame(index=raw.index)
    # Explicit missingness indicator before causal forward-fill
    df["TNX_Was_Missing"] = raw["TNX_Close"].isna().astype(int)
    clean = raw.ffill()

    # Keep reference price & log returns
    close = clean["SPY_Close"]
    log_ret = np.log(close / close.shift(1))
    qqq_ret = np.log(clean["QQQ_Close"] / clean["QQQ_Close"].shift(1))
    gld_ret = np.log(clean["GLD_Close"] / clean["GLD_Close"].shift(1))

    df["SPY_Close"] = close
    df["SPY_LogRet"] = log_ret

    # -------------------------------------------------------------------------
    # 1. Volatility & Risk Features (HAR-RV + Parkinson Intraday + Leverage)
    # -------------------------------------------------------------------------
    ann_scale = np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    df["RV_1d"] = log_ret.abs() * ann_scale
    df["RV_5d"] = np.sqrt((log_ret ** 2).rolling(5).mean()) * ann_scale
    df["RV_22d"] = np.sqrt((log_ret ** 2).rolling(22).mean()) * ann_scale
    df["RV_66d"] = np.sqrt((log_ret ** 2).rolling(66).mean()) * ann_scale

    # Parkinson intraday high-low volatility estimator
    hl_log = np.log(clean["SPY_High"] / clean["SPY_Low"])
    park_daily = np.sqrt((hl_log ** 2) / (4.0 * np.log(2.0))) * ann_scale
    df["Parkinson_Vol_1d"] = park_daily
    df["Parkinson_Vol_5d"] = park_daily.rolling(5).mean()
    df["Intraday_Range_Pct"] = ((clean["SPY_High"] - clean["SPY_Low"]) / close) * 100.0
    df["Overnight_Gap_Pct"] = np.log(clean["SPY_Open"] / close.shift(1)) * 100.0

    # Leverage / asymmetric downside volatility features
    neg_ret = log_ret.clip(upper=0.0)
    df["Neg_Ret_1d"] = neg_ret * 100.0
    df["Downside_Vol_5d"] = np.sqrt((neg_ret ** 2).rolling(5).mean()) * ann_scale
    df["RV_Ratio_5_22"] = df["RV_5d"] / df["RV_22d"].replace(0.0, np.nan)

    # -------------------------------------------------------------------------
    # 2. Lagged Returns, Momentum & Technical Indicators (strictly <= t)
    # -------------------------------------------------------------------------
    df["Ret_Lag0"] = log_ret * 100.0              # day t return
    df["Ret_Lag1"] = log_ret.shift(1) * 100.0     # day t-1 return
    df["Ret_Lag2"] = log_ret.shift(2) * 100.0     # day t-2 return
    df["Ret_Lag5"] = log_ret.shift(5) * 100.0     # day t-5 return

    df["Mom_5d"] = np.log(close / close.shift(5)) * 100.0
    df["Mom_21d"] = np.log(close / close.shift(21)) * 100.0
    df["Mom_63d"] = np.log(close / close.shift(63)) * 100.0

    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    sma200 = close.rolling(200).mean()
    df["Dist_SMA20_Pct"] = (close / sma20 - 1.0) * 100.0
    df["Dist_SMA50_Pct"] = (close / sma50 - 1.0) * 100.0
    df["Dist_SMA200_Pct"] = (close / sma200 - 1.0) * 100.0

    df["RSI_14"] = compute_rsi(close, window=14)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    df["MACD_Hist_Pct"] = ((macd - signal) / close) * 100.0

    # Liquidity / volume surge
    df["Vol_Ratio_20d"] = clean["SPY_Volume"] / clean["SPY_Volume"].rolling(20).mean()

    # -------------------------------------------------------------------------
    # 3. Cross-Market Macro & Sentiment Signals (strictly <= t)
    # -------------------------------------------------------------------------
    df["VIX_Close"] = clean["VIX_Close"]
    df["VIX_Change_1d"] = clean["VIX_Close"].diff(1)
    df["VIX_Change_5d"] = clean["VIX_Close"].diff(5)
    df["VIX_RV22_Spread"] = clean["VIX_Close"] - df["RV_22d"]

    df["TNX_Close"] = clean["TNX_Close"]
    df["TNX_Change_5d"] = clean["TNX_Close"].diff(5)
    df["TNX_Change_21d"] = clean["TNX_Close"].diff(21)

    df["QQQ_SPY_Spread_5d"] = (qqq_ret.rolling(5).sum() - log_ret.rolling(5).sum()) * 100.0
    df["GLD_Ret_5d"] = gld_ret.rolling(5).sum() * 100.0

    # Calendar cyclical features
    df["DayOfWeek"] = df.index.day_of_week
    df["Month_Sin"] = np.sin(2.0 * np.pi * df.index.month / 12.0)
    df["Month_Cos"] = np.cos(2.0 * np.pi * df.index.month / 12.0)

    # -------------------------------------------------------------------------
    # 4. Observable Market Regime Labels at Day t (for Slice Error Analysis)
    # -------------------------------------------------------------------------
    df["VIX_Regime"] = pd.cut(
        df["VIX_Close"],
        bins=[-np.inf, 15.0, 25.0, np.inf],
        labels=["Low Vol (VIX<15)", "Normal (VIX 15-25)", "High Vol (VIX>25)"],
    ).astype(str)
    df["Trend_Regime"] = np.where(close >= sma200, "Uptrend (>=SMA200)", "Downtrend (<SMA200)")

    # -------------------------------------------------------------------------
    # 5. Strictly Future Targets (t+1 and t+1..t+5)
    # -------------------------------------------------------------------------
    # Task A: Next-day log return (%) and next-day close price
    df["Target_Next_LogRet_Pct"] = log_ret.shift(-1) * 100.0
    df["Target_Next_Close"] = close.shift(-1)
    df["Target_Next_Up"] = (log_ret.shift(-1) > 0.0).astype(float)

    # Task B: Forward 5-day annualized realized volatility (%) over [t+1 .. t+5]
    fwd_sq_sum = sum((log_ret.shift(-k) ** 2) for k in range(1, VOL_HORIZON + 1))
    df["Target_Fwd_RV5"] = np.sqrt(fwd_sq_sum / VOL_HORIZON) * ann_scale

    # Drop warm-up rows (first 200 days for SMA200) and tail 5 days lacking forward targets
    n_before = len(df)
    df_model = df.dropna().copy()
    n_after = len(df_model)

    # Assign strict chronological split labels
    df_model["Split"] = np.where(
        df_model.index <= pd.Timestamp(TRAIN_END),
        "Train",
        np.where(df_model.index <= pd.Timestamp(VAL_END), "Validation", "Test"),
    )

    df_model.to_csv(FEATURES_PATH, index=True)

    split_counts = df_model["Split"].value_counts().to_dict()
    split_ranges = {
        sp: {
            "rows": int(len(grp)),
            "start": str(grp.index.min().date()),
            "end": str(grp.index.max().date()),
            "pct_of_total": round(len(grp) / len(df_model) * 100.0, 1),
        }
        for sp, grp in df_model.groupby("Split", sort=False)
    }

    meta = {
        "rows_before_warmup_trim": int(n_before),
        "rows_modeled": int(n_after),
        "warmup_and_tail_dropped": int(n_before - n_after),
        "n_feature_columns": int(len([c for c in df_model.columns if c not in {
            "SPY_Close", "SPY_LogRet", "VIX_Regime", "Trend_Regime",
            "Target_Next_LogRet_Pct", "Target_Next_Close", "Target_Next_Up",
            "Target_Fwd_RV5", "Split"
        }])),
        "splits": split_ranges,
    }
    with open(DATA_PROCESSED_DIR / "feature_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Feature Engineering Complete!")
    print(f"  Modeled rows: {n_after} (dropped {n_before - n_after} warm-up/tail rows)")
    print(f"  Engineered features: {meta['n_feature_columns']}")
    for sp in ["Train", "Validation", "Test"]:
        info = split_ranges[sp]
        print(f"  {sp:10s}: {info['rows']:4d} rows ({info['pct_of_total']:4.1f}%) | {info['start']} -> {info['end']}")
    return df_model


if __name__ == "__main__":
    build_features()
