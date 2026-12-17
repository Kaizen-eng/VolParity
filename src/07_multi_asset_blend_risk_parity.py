"""Phase 2: Enriched Stress Features, Ridge+GB Blending Ablation & 5-Asset Risk Parity.

Extends the core SPY pipeline with two institutional-grade upgrades:
  1. Enriched Market-Stress Ablation & Ensembling on SPY:
     - Adds VIX Term Structure (^VIX / ^VIX3M contango/backwardation) and
       Credit Spread proxies (HYG vs. LQD) plus rate/small-cap stress signals.
     - Evaluates Base Ridge (Phase 1) vs. Enriched Ridge vs. Enriched GB vs.
       Validation-optimized Ridge+GB Blend with 95% moving-block bootstrap CIs.
  2. Multi-Asset Volatility Forecasting & Risk-Parity Portfolio Construction:
     - Trains leak-free Ridge+GB blended 5-day volatility forecasters across
       5 distinct ETFs: SPY (Large-Cap), QQQ (Tech), IWM (Small-Cap),
       TLT (Long Treasuries), and GLD (Gold).
     - Benchmarks 6 strictly out-of-sample portfolio strategies on Held-Out Test
       (H2 2024 - 2025, net of 2 bps turnover cost) and audits realized asset
       risk contributions.
"""

import json
import os
import sys
import time
import warnings
from pathlib import Path

os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR,
    MULTI_ASSET_RAW_PATH,
    PHASE2_RESULTS_PATH,
    PORTFOLIO_ASSETS,
    RANDOM_STATE,
    TABLES_DIR,
    TRADING_DAYS_PER_YEAR,
    TRAIN_END,
    VAL_END,
    VOL_HORIZON,
)

CATEGORICAL_COLS = ["DayOfWeek"]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def qlike_loss(y_true_vol: np.ndarray, y_pred_vol: np.ndarray) -> float:
    v_true = np.maximum(y_true_vol, 1e-3) ** 2
    v_pred = np.maximum(y_pred_vol, 1e-3) ** 2
    ratio = v_true / v_pred
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def eval_vol(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p = np.clip(y_pred, 1.0, None)
    return {
        "RMSE": round(rmse(y_true, p), 4),
        "MAE": round(float(mean_absolute_error(y_true, p)), 4),
        "MAPE_Pct": round(mape(y_true, p), 2),
        "R2": round(float(r2_score(y_true, p)), 4),
        "QLIKE": round(qlike_loss(y_true, p), 4),
    }


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLS,
            ),
        ],
        remainder="drop",
    )


def moving_block_bootstrap_ci(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray | None = None,
    metric_fn=rmse,
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))
    max_start = max(1, n - block_size + 1)

    vals = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        va = metric_fn(y_true[idx], pred_a[idx])
        vals[b] = va if pred_b is None else (va - metric_fn(y_true[idx], pred_b[idx]))

    point = metric_fn(y_true, pred_a) if pred_b is None else (metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {
        "point": round(float(point), 4),
        "ci_low": round(float(lo), 4),
        "ci_high": round(float(hi), 4),
        "significant_improvement": bool(hi < 0.0) if pred_b is not None else None,
    }


def build_shared_stress_features(clean: pd.DataFrame, tnx_was_missing: pd.Series) -> pd.DataFrame:
    """Strictly causal cross-market macro, VIX term structure, and credit spread signals."""
    ann_scale = np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    s = pd.DataFrame(index=clean.index)

    spy_ret = np.log(clean["SPY_Close"] / clean["SPY_Close"].shift(1))
    qqq_ret = np.log(clean["QQQ_Close"] / clean["QQQ_Close"].shift(1))
    iwm_ret = np.log(clean["IWM_Close"] / clean["IWM_Close"].shift(1))
    tlt_ret = np.log(clean["TLT_Close"] / clean["TLT_Close"].shift(1))
    gld_ret = np.log(clean["GLD_Close"] / clean["GLD_Close"].shift(1))
    hyg_ret = np.log(clean["HYG_Close"] / clean["HYG_Close"].shift(1))
    lqd_ret = np.log(clean["LQD_Close"] / clean["LQD_Close"].shift(1))

    # Core macro & VIX signals
    s["TNX_Was_Missing"] = tnx_was_missing.astype(int)
    s["VIX_Close"] = clean["VIX_Close"]
    s["VIX_Change_1d"] = clean["VIX_Close"].diff(1)
    s["VIX_Change_5d"] = clean["VIX_Close"].diff(5)
    s["TNX_Close"] = clean["TNX_Close"]
    s["TNX_Change_5d"] = clean["TNX_Close"].diff(5)
    s["TNX_Change_21d"] = clean["TNX_Close"].diff(21)
    s["QQQ_SPY_Spread_5d"] = (qqq_ret.rolling(5).sum() - spy_ret.rolling(5).sum()) * 100.0
    s["GLD_Ret_5d"] = gld_ret.rolling(5).sum() * 100.0

    # NEW Phase 2 stress features: VIX Term Structure (^VIX / ^VIX3M)
    s["VIX_Term_Ratio"] = clean["VIX_Close"] / clean["VIX3M_Close"].replace(0.0, np.nan)
    s["VIX_Term_Spread"] = clean["VIX_Close"] - clean["VIX3M_Close"]
    s["VIX_Term_Inverted"] = (clean["VIX_Close"] > clean["VIX3M_Close"]).astype(int)
    s["VIX_Term_Chg_5d"] = s["VIX_Term_Ratio"].diff(5)

    # NEW Phase 2 stress features: Credit Spreads (HYG vs LQD) & Cross-Asset Stress
    credit_diff = (hyg_ret - lqd_ret) * 100.0
    s["Credit_Spread_Ret_1d"] = credit_diff
    s["Credit_Spread_Ret_5d"] = credit_diff.rolling(5).sum()
    s["Credit_Spread_Ret_21d"] = credit_diff.rolling(21).sum()
    s["HYG_RV_5d"] = np.sqrt((hyg_ret ** 2).rolling(5).mean()) * ann_scale
    s["TLT_RV_5d"] = np.sqrt((tlt_ret ** 2).rolling(5).mean()) * ann_scale
    s["IWM_SPY_Spread_5d"] = (iwm_ret.rolling(5).sum() - spy_ret.rolling(5).sum()) * 100.0
    s["SPY_RV_5d_Ref"] = np.sqrt((spy_ret ** 2).rolling(5).mean()) * ann_scale

    # Calendar features
    s["DayOfWeek"] = s.index.day_of_week
    s["Month_Sin"] = np.sin(2.0 * np.pi * s.index.month / 12.0)
    s["Month_Cos"] = np.cos(2.0 * np.pi * s.index.month / 12.0)
    return s


def build_asset_dataset(clean: pd.DataFrame, shared_stress: pd.DataFrame, asset: str) -> pd.DataFrame:
    """Build strictly causal per-asset feature matrix + forward 5-day RV target."""
    ann_scale = np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0
    close = clean[f"{asset}_Close"]
    high = clean[f"{asset}_High"]
    low = clean[f"{asset}_Low"]
    open_ = clean[f"{asset}_Open"]
    vol = clean[f"{asset}_Volume"]
    log_ret = np.log(close / close.shift(1))

    df = pd.DataFrame(index=clean.index)
    df["Close"] = close
    df["LogRet"] = log_ret
    df["Next_SimpleRet"] = close.pct_change().shift(-1)

    # HAR-RV & Parkinson intraday volatility
    df["RV_1d"] = log_ret.abs() * ann_scale
    df["RV_5d"] = np.sqrt((log_ret ** 2).rolling(5).mean()) * ann_scale
    df["RV_22d"] = np.sqrt((log_ret ** 2).rolling(22).mean()) * ann_scale
    df["RV_66d"] = np.sqrt((log_ret ** 2).rolling(66).mean()) * ann_scale

    hl_log = np.log(high / low)
    park_daily = np.sqrt((hl_log ** 2) / (4.0 * np.log(2.0))) * ann_scale
    df["Parkinson_Vol_1d"] = park_daily
    df["Parkinson_Vol_5d"] = park_daily.rolling(5).mean()
    df["Intraday_Range_Pct"] = ((high - low) / close) * 100.0
    df["Overnight_Gap_Pct"] = np.log(open_ / close.shift(1)) * 100.0

    # Leverage / asymmetric downside volatility
    neg_ret = log_ret.clip(upper=0.0)
    df["Neg_Ret_1d"] = neg_ret * 100.0
    df["Downside_Vol_5d"] = np.sqrt((neg_ret ** 2).rolling(5).mean()) * ann_scale
    df["RV_Ratio_5_22"] = df["RV_5d"] / df["RV_22d"].replace(0.0, np.nan)
    df["VIX_RV22_Spread"] = clean["VIX_Close"] - df["RV_22d"]

    # Momentum & technicals
    df["Ret_Lag0"] = log_ret * 100.0
    df["Ret_Lag1"] = log_ret.shift(1) * 100.0
    df["Ret_Lag2"] = log_ret.shift(2) * 100.0
    df["Ret_Lag5"] = log_ret.shift(5) * 100.0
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
    df["Vol_Ratio_20d"] = vol / vol.rolling(20).mean()

    # Merge shared macro & market-stress signals
    df = pd.concat([df, shared_stress], axis=1)

    # Forward 5-day realized volatility target (strictly future t+1..t+5)
    fwd_sq = sum((log_ret.shift(-k) ** 2) for k in range(1, VOL_HORIZON + 1))
    df["Target_Fwd_RV5"] = np.sqrt(fwd_sq / VOL_HORIZON) * ann_scale

    df = df.dropna().copy()
    df["Split"] = np.where(
        df.index <= pd.Timestamp(TRAIN_END),
        "Train",
        np.where(df.index <= pd.Timestamp(VAL_END), "Validation", "Test"),
    )
    return df


def fit_and_blend_asset(
    df: pd.DataFrame,
    feature_cols: list[str],
    asset_name: str,
    compute_importance: bool = False,
) -> dict:
    """Tune Ridge & GB on Train, optimize blend weight on Val, retrain on Train+Val -> Test."""
    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]
    tr = df[df["Split"] == "Train"]
    va = df[df["Split"] == "Validation"]
    tv = pd.concat([tr, va])
    te = df[df["Split"] == "Test"]

    X_tr, y_tr = tr[feature_cols], tr["Target_Fwd_RV5"].values
    X_va, y_va = va[feature_cols], va["Target_Fwd_RV5"].values
    X_tv, y_tv = tv[feature_cols], tv["Target_Fwd_RV5"].values
    X_te, y_te = te[feature_cols], te["Target_Fwd_RV5"].values

    tscv = TimeSeriesSplit(n_splits=5)

    # Baselines: Naive Persistence & HAR-RV
    naive_va = va["RV_5d"].values
    naive_te = te["RV_5d"].values
    har_cols = ["RV_1d", "RV_5d", "RV_22d"]
    har_tr = LinearRegression().fit(tr[har_cols], y_tr)
    har_va = np.clip(har_tr.predict(va[har_cols]), 1.0, None)
    har_tv = LinearRegression().fit(tv[har_cols], y_tv)
    har_te = np.clip(har_tv.predict(te[har_cols]), 1.0, None)

    # 1. Enriched Ridge Regression
    ridge_pipe = Pipeline([("prep", build_preprocessor(numeric_cols)), ("model", Ridge())])
    gs_ridge = GridSearchCV(
        ridge_pipe,
        {"model__alpha": [10.0, 50.0, 200.0, 500.0, 1000.0, 2500.0]},
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    gs_ridge.fit(X_tr, y_tr)
    ridge_fit_s = time.perf_counter() - t0
    ridge_est = gs_ridge.best_estimator_
    ridge_va = np.clip(ridge_est.predict(X_va), 1.0, None)

    # 2. Enriched Gradient Boosting
    gb_pipe = Pipeline([
        ("prep", build_preprocessor(numeric_cols)),
        ("model", GradientBoostingRegressor(random_state=RANDOM_STATE)),
    ])
    gs_gb = GridSearchCV(
        gb_pipe,
        {
            "model__n_estimators": [100, 180],
            "model__learning_rate": [0.03, 0.05],
            "model__max_depth": [2, 3],
            "model__min_samples_leaf": [15, 30],
            "model__subsample": [0.8],
        },
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
    )
    t0 = time.perf_counter()
    gs_gb.fit(X_tr, y_tr)
    gb_fit_s = time.perf_counter() - t0
    gb_est = gs_gb.best_estimator_
    gb_va = np.clip(gb_est.predict(X_va), 1.0, None)

    # 3. Validation-Tuned Ridge + GB Blend (jointly optimizes normalized RMSE + QLIKE on Validation)
    # Constrain w_ridge in [0.20, 0.80] to guarantee genuine ensemble diversification
    weights_grid = np.linspace(0.20, 0.80, 13)
    base_rmse = min(rmse(y_va, ridge_va), rmse(y_va, gb_va))
    base_qlike = min(qlike_loss(y_va, ridge_va), qlike_loss(y_va, gb_va))
    best_w = 0.50
    best_score = np.inf
    for w in weights_grid:
        p_va = w * ridge_va + (1.0 - w) * gb_va
        score = 0.5 * (rmse(y_va, p_va) / base_rmse) + 0.5 * (qlike_loss(y_va, p_va) / base_qlike)
        if score < best_score:
            best_score = score
            best_w = float(w)
    blend_va = best_w * ridge_va + (1.0 - best_w) * gb_va

    # Retrain both models on Train + Validation and score Held-Out Test ONCE
    ridge_est.fit(X_tv, y_tv)
    gb_est.fit(X_tv, y_tv)
    ridge_te = np.clip(ridge_est.predict(X_te), 1.0, None)
    gb_te = np.clip(gb_est.predict(X_te), 1.0, None)
    blend_te = best_w * ridge_te + (1.0 - best_w) * gb_te

    # Bootstrap 95% CI on Test: Blend vs Naive Persistence and Blend vs HAR-RV
    boot_vs_naive = moving_block_bootstrap_ci(y_te, blend_te, naive_te, rmse, block_size=5, n_boot=1000)
    boot_vs_har = moving_block_bootstrap_ci(y_te, blend_te, har_te, rmse, block_size=5, n_boot=1000)
    boot_qlike_vs_naive = moving_block_bootstrap_ci(y_te, blend_te, naive_te, qlike_loss, block_size=5, n_boot=1000)

    # Optional permutation importance on Test for SPY enriched model
    top_feats = None
    if compute_importance:
        perm_r = permutation_importance(
            ridge_est, X_te, y_te, scoring="neg_root_mean_squared_error", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1
        )
        perm_g = permutation_importance(
            gb_est, X_te, y_te, scoring="neg_root_mean_squared_error", n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1
        )
        imp_mean = best_w * perm_r.importances_mean + (1.0 - best_w) * perm_g.importances_mean
        imp_std = np.sqrt((best_w * perm_r.importances_std) ** 2 + ((1.0 - best_w) * perm_g.importances_std) ** 2)
        imp_df = pd.DataFrame({
            "Feature": feature_cols,
            "RMSE_Increase_Mean": imp_mean,
            "RMSE_Increase_Std": imp_std,
        }).sort_values("RMSE_Increase_Mean", ascending=False).reset_index(drop=True)
        imp_df.to_csv(TABLES_DIR / "phase2_spy_enriched_feature_importance.csv", index=False)
        top_feats = imp_df.head(12).round(4).to_dict(orient="records")

    return {
        "asset": asset_name,
        "ridge_alpha": gs_ridge.best_params_["model__alpha"],
        "gb_params": {k.replace("model__", ""): v for k, v in gs_gb.best_params_.items()},
        "blend_weight_ridge": round(best_w, 2),
        "blend_weight_gb": round(1.0 - best_w, 2),
        "fit_time_s": round(ridge_fit_s + gb_fit_s, 2),
        "val_metrics": {
            "Naive_RV5": eval_vol(y_va, naive_va),
            "HAR_RV": eval_vol(y_va, har_va),
            "Enriched_Ridge": eval_vol(y_va, ridge_va),
            "Enriched_GB": eval_vol(y_va, gb_va),
            "Enriched_Blend": eval_vol(y_va, blend_va),
        },
        "test_metrics": {
            "Naive_RV5": eval_vol(y_te, naive_te),
            "HAR_RV": eval_vol(y_te, har_te),
            "Enriched_Ridge": eval_vol(y_te, ridge_te),
            "Enriched_GB": eval_vol(y_te, gb_te),
            "Enriched_Blend": eval_vol(y_te, blend_te),
        },
        "bootstrap_test": {
            "blend_minus_naive_rmse": boot_vs_naive,
            "blend_minus_har_rmse": boot_vs_har,
            "blend_minus_naive_qlike": boot_qlike_vs_naive,
        },
        "test_series": pd.DataFrame(
            {
                "Actual_RV5": y_te,
                "Naive_RV5": naive_te,
                "HAR_RV": har_te,
                "Pred_Ridge": ridge_te,
                "Pred_GB": gb_te,
                "Pred_Blend": blend_te,
                "Trailing_RV22": te["RV_22d"].values,
                "Next_SimpleRet": te["Next_SimpleRet"].values,
            },
            index=te.index,
        ),
        "top_features": top_feats,
    }


def compute_portfolio_metrics(daily_ret: np.ndarray, turnover: np.ndarray) -> dict:
    """Compute institutional return, risk, drawdown, and risk-adjusted metrics."""
    eq = np.cumprod(1.0 + daily_ret)
    dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
    n = len(daily_ret)
    total_ret = (eq[-1] - 1.0) * 100.0
    ann_ret = (eq[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1.0) * 100.0
    ann_vol = float(np.std(daily_ret, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)
    downside = daily_ret[daily_ret < 0.0]
    downside_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0) if len(downside) else 1e-6
    sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
    sortino = float(ann_ret / downside_vol) if downside_vol > 0 else 0.0
    max_dd = float(dd.min())
    calmar = float(ann_ret / abs(max_dd)) if max_dd < 0 else 0.0
    return {
        "Total_Return_Pct": round(float(total_ret), 2),
        "Ann_Return_Pct": round(float(ann_ret), 2),
        "Ann_Vol_Pct": round(ann_vol, 2),
        "Sharpe_Ratio": round(sharpe, 2),
        "Sortino_Ratio": round(sortino, 2),
        "Max_Drawdown_Pct": round(max_dd, 2),
        "Calmar_Ratio": round(calmar, 2),
        "Avg_Daily_Turnover_Pct": round(float(np.mean(turnover) * 100.0), 2),
    }


def realized_risk_contributions(weights_df: pd.DataFrame, returns_df: pd.DataFrame) -> dict[str, float]:
    """Compute realized % share of portfolio variance contributed by each asset."""
    w_mean = weights_df.mean().values
    cov = returns_df.cov().values * TRADING_DAYS_PER_YEAR
    port_var = float(w_mean @ cov @ w_mean)
    if port_var <= 0:
        return {col: 0.0 for col in weights_df.columns}
    mrc = cov @ w_mean
    rc_pct = (w_mean * mrc) / port_var * 100.0
    return {col: round(float(val), 1) for col, val in zip(weights_df.columns, rc_pct)}


def bootstrap_portfolio_diff(
    ret_a: np.ndarray,
    ret_b: np.ndarray,
    block_size: int = 5,
    n_boot: int = 1000,
    seed: int = RANDOM_STATE,
) -> dict:
    """Moving-block bootstrap 95% CIs for Volatility and Sharpe difference (A - B)."""
    rng = np.random.default_rng(seed)
    n = len(ret_a)
    n_blocks = int(np.ceil(n / block_size))
    max_start = max(1, n - block_size + 1)

    vol_diffs = np.empty(n_boot)
    sharpe_diffs = np.empty(n_boot)

    def _stats(r: np.ndarray) -> tuple[float, float]:
        ann_v = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)
        ann_r = float((np.prod(1.0 + r) ** (TRADING_DAYS_PER_YEAR / len(r)) - 1.0) * 100.0)
        return ann_v, (ann_r / ann_v if ann_v > 0 else 0.0)

    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        va, sa = _stats(ret_a[idx])
        vb, sb = _stats(ret_b[idx])
        vol_diffs[b] = va - vb
        sharpe_diffs[b] = sa - sb

    va0, sa0 = _stats(ret_a)
    vb0, sb0 = _stats(ret_b)
    return {
        "vol_diff_pct": {
            "point": round(va0 - vb0, 2),
            "ci_low": round(float(np.percentile(vol_diffs, 2.5)), 2),
            "ci_high": round(float(np.percentile(vol_diffs, 97.5)), 2),
            "significant_lower_vol": bool(np.percentile(vol_diffs, 97.5) < 0.0),
        },
        "sharpe_diff": {
            "point": round(sa0 - sb0, 2),
            "ci_low": round(float(np.percentile(sharpe_diffs, 2.5)), 2),
            "ci_high": round(float(np.percentile(sharpe_diffs, 97.5)), 2),
            "significant_higher_sharpe": bool(np.percentile(sharpe_diffs, 2.5) > 0.0),
        },
    }


def main() -> None:
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(MULTI_ASSET_RAW_PATH, parse_dates=["Date"], index_col="Date").sort_index()
    tnx_was_missing = raw["TNX_Close"].isna()
    clean = raw.ffill()
    assert clean.isna().sum().sum() == 0, "Residual NaNs after causal ffill."

    shared_stress = build_shared_stress_features(clean, tnx_was_missing)

    # Identify Phase 1 base feature set vs Phase 2 enriched stress features for SPY ablation
    new_stress_cols = [
        "VIX_Term_Ratio",
        "VIX_Term_Spread",
        "VIX_Term_Inverted",
        "VIX_Term_Chg_5d",
        "Credit_Spread_Ret_1d",
        "Credit_Spread_Ret_5d",
        "Credit_Spread_Ret_21d",
        "HYG_RV_5d",
        "TLT_RV_5d",
        "IWM_SPY_Spread_5d",
    ]
    exclude_cols = {"Close", "LogRet", "Next_SimpleRet", "Target_Fwd_RV5", "Split", "SPY_RV_5d_Ref"}

    print("=" * 76)
    print("PHASE 2A: SPY Enriched Stress Features & Ridge+GB Blend Ablation")
    print("=" * 76)

    spy_df = build_asset_dataset(clean, shared_stress, "SPY")
    enriched_spy_cols = [c for c in spy_df.columns if c not in exclude_cols]
    base_spy_cols = [c for c in enriched_spy_cols if c not in new_stress_cols]

    # Run Base (Phase 1 feature set) vs Enriched (+10 VIX-term & credit spread features)
    spy_base = fit_and_blend_asset(spy_df, base_spy_cols, "SPY_Base", compute_importance=False)
    spy_enriched = fit_and_blend_asset(spy_df, enriched_spy_cols, "SPY", compute_importance=True)

    # Ablation comparison table on Held-Out Test
    base_te = spy_base["test_series"]
    enr_te = spy_enriched["test_series"]
    y_spy_te = enr_te["Actual_RV5"].values

    ablation_models = [
        ("Naive Persistence (RV_5d)", enr_te["Naive_RV5"].values),
        ("HAR-RV (Corsi 2009)", enr_te["HAR_RV"].values),
        ("Phase 1 Base Ridge (37 feats)", base_te["Pred_Ridge"].values),
        ("Phase 1 Base Blend (Ridge+GB)", base_te["Pred_Blend"].values),
        ("Phase 2 Enriched Ridge (+10 stress feats)", enr_te["Pred_Ridge"].values),
        ("Phase 2 Enriched GB (+10 stress feats)", enr_te["Pred_GB"].values),
        ("Phase 2 Enriched Blend (Ridge+GB)", enr_te["Pred_Blend"].values),
    ]
    ablation_rows = [{"Model": name, **eval_vol(y_spy_te, pred)} for name, pred in ablation_models]
    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(TABLES_DIR / "phase2_spy_ablation.csv", index=False)
    print("\nSPY Ablation Study (Held-Out Test: H2 2024 - 2025):")
    print(ablation_df.to_string(index=False))

    # Bootstrap ablation significance: Enriched Blend vs Base Ridge, HAR-RV, Naive
    ablation_boot = {
        "enriched_blend_minus_base_ridge_rmse": moving_block_bootstrap_ci(y_spy_te, enr_te["Pred_Blend"].values, base_te["Pred_Ridge"].values, rmse),
        "enriched_blend_minus_base_ridge_qlike": moving_block_bootstrap_ci(y_spy_te, enr_te["Pred_Blend"].values, base_te["Pred_Ridge"].values, qlike_loss),
        "enriched_blend_minus_har_rmse": spy_enriched["bootstrap_test"]["blend_minus_har_rmse"],
        "enriched_blend_minus_naive_rmse": spy_enriched["bootstrap_test"]["blend_minus_naive_rmse"],
        "enriched_blend_minus_naive_qlike": spy_enriched["bootstrap_test"]["blend_minus_naive_qlike"],
    }
    print(f"\nSPY Enriched Blend Weights (Val-tuned): Ridge={spy_enriched['blend_weight_ridge']:.2f}, GB={spy_enriched['blend_weight_gb']:.2f}")
    print(f"  ΔRMSE (Enriched Blend - Base Ridge):  {ablation_boot['enriched_blend_minus_base_ridge_rmse']}")
    print(f"  ΔQLIKE (Enriched Blend - Base Ridge): {ablation_boot['enriched_blend_minus_base_ridge_qlike']}")

    # -------------------------------------------------------------------------
    # PHASE 2B: Multi-Asset Volatility Forecasting Across All 5 ETFs
    # -------------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("PHASE 2B: Multi-Asset 5-ETF Volatility Forecasting (SPY, QQQ, IWM, TLT, GLD)")
    print("=" * 76)

    asset_results = {"SPY": spy_enriched}
    for asset in ["QQQ", "IWM", "TLT", "GLD"]:
        adf = build_asset_dataset(clean, shared_stress, asset)
        cols = [c for c in adf.columns if c not in {"Close", "LogRet", "Next_SimpleRet", "Target_Fwd_RV5", "Split"}]
        print(f"  Training & blending enriched volatility models for {asset} ({PORTFOLIO_ASSETS[asset]})...")
        asset_results[asset] = fit_and_blend_asset(adf, cols, asset, compute_importance=False)

    multi_rows = []
    for asset in PORTFOLIO_ASSETS:
        ar = asset_results[asset]
        tm = ar["test_metrics"]
        naive_r = tm["Naive_RV5"]["RMSE"]
        har_r = tm["HAR_RV"]["RMSE"]
        blend_r = tm["Enriched_Blend"]["RMSE"]
        boot_n = ar["bootstrap_test"]["blend_minus_naive_rmse"]
        multi_rows.append({
            "Asset": asset,
            "Asset_Class": PORTFOLIO_ASSETS[asset],
            "Blend_W_Ridge": ar["blend_weight_ridge"],
            "Naive_RMSE": naive_r,
            "HAR_RMSE": har_r,
            "Blend_RMSE": blend_r,
            "Blend_MAE": tm["Enriched_Blend"]["MAE"],
            "Blend_R2": tm["Enriched_Blend"]["R2"],
            "Blend_QLIKE": tm["Enriched_Blend"]["QLIKE"],
            "Naive_QLIKE": tm["Naive_RV5"]["QLIKE"],
            "RMSE_Gain_vs_Naive_Pct": round((1.0 - blend_r / naive_r) * 100.0, 1),
            "RMSE_Gain_vs_HAR_Pct": round((1.0 - blend_r / har_r) * 100.0, 1),
            "Significant_vs_Naive": boot_n["significant_improvement"],
            "CI_vs_Naive": f"[{boot_n['ci_low']:.2f}, {boot_n['ci_high']:.2f}]",
        })
    multi_df = pd.DataFrame(multi_rows)
    multi_df.to_csv(TABLES_DIR / "phase2_multi_asset_vol_evaluation.csv", index=False)
    print("\nMulti-Asset Held-Out Test Volatility Forecast Comparison (H2 2024 - 2025):")
    print(multi_df[["Asset", "Blend_W_Ridge", "Naive_RMSE", "HAR_RMSE", "Blend_RMSE", "Blend_R2", "Blend_QLIKE", "RMSE_Gain_vs_Naive_Pct", "Significant_vs_Naive"]].to_string(index=False))

    # -------------------------------------------------------------------------
    # PHASE 2C: Multi-Asset Risk-Parity Portfolio Backtest (Held-Out Test)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 76)
    print("PHASE 2C: Out-of-Sample Multi-Asset Risk-Parity Portfolio Backtest")
    print("=" * 76)

    assets = list(PORTFOLIO_ASSETS.keys())
    test_idx = asset_results["SPY"]["test_series"].index

    next_rets = pd.DataFrame({a: asset_results[a]["test_series"]["Next_SimpleRet"] for a in assets}, index=test_idx)
    pred_vols = pd.DataFrame({a: asset_results[a]["test_series"]["Pred_Blend"] for a in assets}, index=test_idx)
    trail_vols = pd.DataFrame({a: asset_results[a]["test_series"]["Trailing_RV22"] for a in assets}, index=test_idx)
    actual_vols = pd.DataFrame({a: asset_results[a]["test_series"]["Actual_RV5"] for a in assets}, index=test_idx)

    # Save per-asset test volatility forecasts for plotting
    pred_vols.to_csv(DATA_PROCESSED_DIR / "phase2_multi_asset_pred_vols.csv")
    actual_vols.to_csv(DATA_PROCESSED_DIR / "phase2_multi_asset_actual_vols.csv")

    tx_cost = 0.0002  # 2 bps per dollar traded (realistic institutional ETF execution cost)

    def simulate_weights(weights_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        w = weights_df.values
        r = next_rets.values
        # Daily weight drift & rebalance turnover
        w_prev = np.vstack([w[0:1], w[:-1]])
        turnover = np.sum(np.abs(w - w_prev), axis=1)
        turnover[0] = 0.0
        port_ret = np.sum(w * r, axis=1) - turnover * tx_cost
        return port_ret, turnover

    # Strategy 1: Buy & Hold SPY
    w_spy = pd.DataFrame(0.0, index=test_idx, columns=assets)
    w_spy["SPY"] = 1.0

    # Strategy 2: Classic 60/40 (SPY / TLT)
    w_6040 = pd.DataFrame(0.0, index=test_idx, columns=assets)
    w_6040["SPY"] = 0.60
    w_6040["TLT"] = 0.40

    # Strategy 3: Equal-Weight 5-Asset (20% each)
    w_ew = pd.DataFrame(1.0 / len(assets), index=test_idx, columns=assets)

    # Strategy 4: Trailing Inverse-Volatility Risk Parity (1 / RV_22d)
    inv_trail = 1.0 / trail_vols.clip(lower=3.0)
    w_rp_trail = inv_trail.div(inv_trail.sum(axis=1), axis=0)

    # Strategy 5: ML Forecast Inverse-Volatility Risk Parity (1 / Pred_RV5_Blend)
    # Apply light 3-day EMA smoothing on inverse-vol weights to control daily trading turnover
    inv_ml_raw = 1.0 / pred_vols.clip(lower=3.0)
    w_rp_ml_raw = inv_ml_raw.div(inv_ml_raw.sum(axis=1), axis=0)
    w_rp_ml = w_rp_ml_raw.ewm(span=3, adjust=False).mean()
    w_rp_ml = w_rp_ml.div(w_rp_ml.sum(axis=1), axis=0)

    # Strategy 6: 10% Vol-Targeted ML Risk Parity (scales ML Risk Parity using trailing 63d corr + ML forecasted vols)
    # Estimate strictly causal ex-ante portfolio volatility: sqrt(w^T D_pred R_63d D_pred w)
    all_asset_rets = pd.DataFrame({a: clean[f"{a}_Close"].pct_change() for a in assets})
    target_port_vol = 10.0
    vt_scales = []
    for dt in test_idx:
        # Strictly causal 63-day trailing correlation matrix up to day t
        loc = all_asset_rets.index.get_loc(dt)
        corr_t = all_asset_rets.iloc[max(0, loc - 62): loc + 1].corr().values
        sig_t = pred_vols.loc[dt].values  # annualized %
        cov_t = np.outer(sig_t, sig_t) * corr_t
        wt = w_rp_ml.loc[dt].values
        ex_ante_vol = float(np.sqrt(max(wt @ cov_t @ wt, 1.0)))
        vt_scales.append(np.clip(target_port_vol / ex_ante_vol, 0.35, 1.35))
    vt_scale_s = pd.Series(vt_scales, index=test_idx).ewm(span=3, adjust=False).mean()
    w_rp_ml_vt = w_rp_ml.mul(vt_scale_s, axis=0)

    strategies = {
        "Buy & Hold SPY": w_spy,
        "Classic 60/40 (SPY/TLT)": w_6040,
        "Equal-Weight (5 ETFs)": w_ew,
        "Trailing Risk Parity (1/RV22)": w_rp_trail,
        "ML Forecast Risk Parity": w_rp_ml,
        "10% Vol-Targeted ML Risk Parity": w_rp_ml_vt,
    }

    strat_rows = []
    equity_curves = pd.DataFrame(index=test_idx)
    strat_returns = {}
    risk_contribs = {}

    for name, w_df in strategies.items():
        r_s, to_s = simulate_weights(w_df)
        strat_returns[name] = r_s
        equity_curves[name] = np.cumprod(1.0 + r_s) * 100.0
        metrics = compute_portfolio_metrics(r_s, to_s)
        strat_rows.append({"Strategy": name, **metrics})
        if name in {"Equal-Weight (5 ETFs)", "Trailing Risk Parity (1/RV22)", "ML Forecast Risk Parity"}:
            risk_contribs[name] = realized_risk_contributions(w_df, next_rets)

    bt_df = pd.DataFrame(strat_rows)
    bt_df.to_csv(TABLES_DIR / "phase2_risk_parity_backtest.csv", index=False)
    equity_curves.to_csv(DATA_PROCESSED_DIR / "phase2_portfolio_equity_curves.csv")
    w_rp_ml.to_csv(DATA_PROCESSED_DIR / "phase2_ml_rp_weights.csv")

    print("\nMulti-Asset Portfolio Performance on Held-Out Test (H2 2024 - 2025, Net 2 bps):")
    print(bt_df.to_string(index=False))

    print("\nRealized Percentage Share of Portfolio Variance (Ideal Risk Parity = 20% Each):")
    for sname, rc in risk_contribs.items():
        print(f"  {sname:32s}: {rc}")

    # Bootstrap statistical tests for ML Forecast Risk Parity vs SPY & Equal-Weight
    boot_rp = {
        "ml_rp_vs_spy": bootstrap_portfolio_diff(strat_returns["ML Forecast Risk Parity"], strat_returns["Buy & Hold SPY"]),
        "ml_rp_vs_ew": bootstrap_portfolio_diff(strat_returns["ML Forecast Risk Parity"], strat_returns["Equal-Weight (5 ETFs)"]),
        "ml_rp_vs_6040": bootstrap_portfolio_diff(strat_returns["ML Forecast Risk Parity"], strat_returns["Classic 60/40 (SPY/TLT)"]),
        "vt_ml_rp_vs_spy": bootstrap_portfolio_diff(strat_returns["10% Vol-Targeted ML Risk Parity"], strat_returns["Buy & Hold SPY"]),
    }

    # Save master Phase 2 JSON
    phase2_summary = {
        "spy_ablation": {
            "n_base_features": len(base_spy_cols),
            "n_enriched_features": len(enriched_spy_cols),
            "new_stress_features": new_stress_cols,
            "blend_weights": {
                "ridge": spy_enriched["blend_weight_ridge"],
                "gb": spy_enriched["blend_weight_gb"],
            },
            "ablation_table": ablation_rows,
            "bootstrap_tests": ablation_boot,
            "top_12_features": spy_enriched["top_features"],
        },
        "multi_asset_vol": {
            "assets": PORTFOLIO_ASSETS,
            "evaluation_table": multi_rows,
        },
        "risk_parity_backtest": {
            "tx_cost_bps": 2.0,
            "test_start": str(test_idx.min().date()),
            "test_end": str(test_idx.max().date()),
            "n_days": int(len(test_idx)),
            "performance_table": strat_rows,
            "avg_ml_rp_weights_pct": {col: round(float(w_rp_ml[col].mean() * 100.0), 1) for col in assets},
            "avg_vt_gross_exposure": round(float(vt_scale_s.mean()), 3),
            "realized_risk_contributions_pct": risk_contribs,
            "bootstrap_comparisons": boot_rp,
        },
    }

    with open(PHASE2_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(phase2_summary, f, indent=2)
    print(f"\nSaved complete Phase 2 results to {PHASE2_RESULTS_PATH}")


if __name__ == "__main__":
    main()
