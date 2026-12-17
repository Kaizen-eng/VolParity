"""Step 4: End-to-End Chronological Model Training, Tuning, Evaluation & Diagnostics.

Evaluates two complementary real-world financial forecasting tasks on identical
strictly chronological splits (Train: 2016-2022, Validation: 2023-H1 2024, Test: H2 2024-2025):

  Task A: Next-Day (t+1) SPY Log Return & Reconstructed Close Price Forecasting
          - Naive Random Walk, Historical Drift, ARIMA(1,0,1), Ridge, Random Forest, Gradient Boosting
  Task B: Forward 5-Day (t+1..t+5) Realized Volatility Forecasting (Risk Modeling)
          - Naive Persistence, VIX Implied Vol, RiskMetrics EWMA (lambda=0.94),
            HAR-RV (Corsi 2009), Ridge, Random Forest, Gradient Boosting

Includes TimeSeriesSplit hyperparameter tuning, overfitting diagnostics (train vs val),
retraining of the selected models on Train+Val, held-out Test evaluation, block-bootstrap
95% confidence intervals, regime slice-based error analysis, permutation feature importance,
and an out-of-sample volatility-managed portfolio sizing demonstration.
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
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.tsa.arima.model import ARIMA

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR,
    FEATURES_PATH,
    MODEL_RESULTS_PATH,
    RANDOM_STATE,
    TABLES_DIR,
    TRADING_DAYS_PER_YEAR,
)

META_COLS = {
    "SPY_Close",
    "SPY_LogRet",
    "VIX_Regime",
    "Trend_Regime",
    "Target_Next_LogRet_Pct",
    "Target_Next_Close",
    "Target_Next_Up",
    "Target_Fwd_RV5",
    "Split",
}
CATEGORICAL_COLS = ["DayOfWeek"]


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    return float(np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), eps))) * 100.0)


def qlike_loss(y_true_vol: np.ndarray, y_pred_vol: np.ndarray) -> float:
    """Patton (2011) QLIKE volatility forecast loss (lower is better)."""
    v_true = np.maximum(y_true_vol, 1e-3) ** 2
    v_pred = np.maximum(y_pred_vol, 1e-3) ** 2
    ratio = v_true / v_pred
    return float(np.mean(ratio - np.log(ratio) - 1.0))


def build_preprocessor(numeric_cols: list[str]) -> ColumnTransformer:
    """Leak-free preprocessing: scale numeric features & one-hot encode nominal DayOfWeek."""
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
    """Compute moving-block bootstrap 95% CI for a metric or metric difference (A - B)."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    n_blocks = int(np.ceil(n / block_size))
    max_start = max(1, n - block_size + 1)

    stats = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, max_start, size=n_blocks)
        idx = np.concatenate([np.arange(s, min(s + block_size, n)) for s in starts])[:n]
        val_a = metric_fn(y_true[idx], pred_a[idx])
        if pred_b is not None:
            val_b = metric_fn(y_true[idx], pred_b[idx])
            stats[b] = val_a - val_b
        else:
            stats[b] = val_a

    point = metric_fn(y_true, pred_a) if pred_b is None else (metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b))
    ci_low, ci_high = np.percentile(stats, [2.5, 97.5])
    return {
        "point": round(float(point), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "significant_improvement": bool(ci_high < 0.0) if pred_b is not None else None,
    }


def compute_ewma_vol(log_ret_series: pd.Series, lam: float = 0.94) -> pd.Series:
    """Strictly causal RiskMetrics EWMA annualized volatility (%) series."""
    r2 = (log_ret_series.values ** 2)
    var = np.zeros_like(r2)
    # Initialize with first 20 squared returns (strictly within early warm-up before Train starts)
    var[0] = np.mean(r2[:20])
    for t in range(1, len(r2)):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r2[t]
    return pd.Series(np.sqrt(var * TRADING_DAYS_PER_YEAR) * 100.0, index=log_ret_series.index)


def evaluate_return_metrics(
    y_ret_true: np.ndarray,
    y_ret_pred: np.ndarray,
    prev_close: np.ndarray,
    next_close_true: np.ndarray,
) -> dict:
    """Compute return-space and reconstructed price-space accuracy metrics."""
    pred_close = prev_close * np.exp(y_ret_pred / 100.0)
    dir_acc = float(np.mean((y_ret_pred >= 0.0) == (y_ret_true > 0.0)) * 100.0)
    return {
        "Ret_RMSE_Pct": round(rmse(y_ret_true, y_ret_pred), 4),
        "Ret_MAE_Pct": round(float(mean_absolute_error(y_ret_true, y_ret_pred)), 4),
        "Ret_R2": round(float(r2_score(y_ret_true, y_ret_pred)), 4),
        "Dir_Acc_Pct": round(dir_acc, 2),
        "Price_RMSE_USD": round(rmse(next_close_true, pred_close), 4),
        "Price_MAE_USD": round(float(mean_absolute_error(next_close_true, pred_close)), 4),
        "Price_MAPE_Pct": round(mape(next_close_true, pred_close), 4),
    }


def evaluate_vol_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute statistical and finance-specific (QLIKE) volatility forecast metrics."""
    y_pred_pos = np.clip(y_pred, 1.0, None)
    return {
        "RMSE": round(rmse(y_true, y_pred_pos), 4),
        "MAE": round(float(mean_absolute_error(y_true, y_pred_pos)), 4),
        "MAPE_Pct": round(mape(y_true, y_pred_pos), 2),
        "R2": round(float(r2_score(y_true, y_pred_pos)), 4),
        "QLIKE": round(qlike_loss(y_true, y_pred_pos), 4),
    }


def arima_one_step_forecast(train_series: pd.Series, eval_series: pd.Series, order=(1, 0, 1)) -> tuple[np.ndarray, float, float]:
    """Fit ARIMA on train_series and produce strictly causal 1-step-ahead forecasts on eval_series."""
    t0 = time.perf_counter()
    model = ARIMA(train_series.values, order=order)
    res = model.fit()
    fit_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    # Apply fixed train-estimated ARIMA parameters across full sequence -> causal 1-step predictions
    full_vals = np.concatenate([train_series.values, eval_series.values])
    applied = res.apply(full_vals)
    # In-sample 1-step predictions for eval slice correspond to indices len(train) .. end-1
    preds = applied.fittedvalues[len(train_series):]
    inf_ms = (time.perf_counter() - t1) * 1000.0
    return np.asarray(preds), fit_time, inf_ms


def run_task_a_returns(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
) -> tuple[dict, pd.DataFrame]:
    """Task A: Next-Day SPY Log Return & Reconstructed Close Price Forecasting."""
    print("\n" + "=" * 72)
    print("TASK A: Next-Day (t+1) SPY Return & Reconstructed Price Forecasting")
    print("=" * 72)

    X_train, y_train = train_df[feature_cols], train_df["Target_Next_LogRet_Pct"].values
    X_val, y_val = val_df[feature_cols], val_df["Target_Next_LogRet_Pct"].values
    X_tv = pd.concat([train_df, val_df])[feature_cols]
    y_tv = pd.concat([train_df, val_df])["Target_Next_LogRet_Pct"].values
    X_test, y_test = test_df[feature_cols], test_df["Target_Next_LogRet_Pct"].values

    tscv = TimeSeriesSplit(n_splits=5)
    val_rows = []
    val_preds = {}
    tuned_estimators = {}

    # 1. Naive Random Walk (0% expected daily return => P_hat[t+1] = P[t])
    rw_val = np.zeros_like(y_val)
    val_preds["Naive Random Walk"] = rw_val
    m_tr = evaluate_return_metrics(y_train, np.zeros_like(y_train), train_df["SPY_Close"].values, train_df["Target_Next_Close"].values)
    m_va = evaluate_return_metrics(y_val, rw_val, val_df["SPY_Close"].values, val_df["Target_Next_Close"].values)
    val_rows.append({"Model": "Naive Random Walk", "Train_Ret_RMSE": m_tr["Ret_RMSE_Pct"], **m_va, "Fit_Time_s": 0.0, "Inf_Time_ms": 0.01})

    # 2. Historical Mean Drift Baseline
    t0 = time.perf_counter()
    drift_mean = float(np.mean(y_train))
    fit_t = time.perf_counter() - t0
    drift_val = np.full_like(y_val, drift_mean)
    val_preds["Historical Drift"] = drift_val
    m_tr = evaluate_return_metrics(y_train, np.full_like(y_train, drift_mean), train_df["SPY_Close"].values, train_df["Target_Next_Close"].values)
    m_va = evaluate_return_metrics(y_val, drift_val, val_df["SPY_Close"].values, val_df["Target_Next_Close"].values)
    val_rows.append({"Model": "Historical Drift", "Train_Ret_RMSE": m_tr["Ret_RMSE_Pct"], **m_va, "Fit_Time_s": round(fit_t, 4), "Inf_Time_ms": 0.01})

    # 3. ARIMA(1,0,1) on stationary daily log returns (%)
    # Note: train_df["SPY_LogRet"]*100 is day t return; Target_Next_LogRet_Pct is day t+1 return.
    arima_val_pred, arima_fit_t, arima_inf_ms = arima_one_step_forecast(
        train_df["SPY_LogRet"] * 100.0,
        val_df["Target_Next_LogRet_Pct"],
        order=(1, 0, 1),
    )
    arima_train_model = ARIMA((train_df["SPY_LogRet"] * 100.0).values, order=(1, 0, 1)).fit()
    val_preds["ARIMA(1,0,1)"] = arima_val_pred
    m_tr = evaluate_return_metrics(y_train, arima_train_model.fittedvalues, train_df["SPY_Close"].values, train_df["Target_Next_Close"].values)
    m_va = evaluate_return_metrics(y_val, arima_val_pred, val_df["SPY_Close"].values, val_df["Target_Next_Close"].values)
    val_rows.append({"Model": "ARIMA(1,0,1)", "Train_Ret_RMSE": m_tr["Ret_RMSE_Pct"], **m_va, "Fit_Time_s": round(arima_fit_t, 3), "Inf_Time_ms": round(arima_inf_ms, 2)})

    # 4. Tuned ML Models (strictly Pipeline with TimeSeriesSplit CV inside Train)
    ml_specs = {
        "Ridge Regression": (
            Ridge(),
            {"model__alpha": [10.0, 100.0, 500.0, 2000.0, 10000.0]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {"model__n_estimators": [150], "model__max_depth": [3, 5], "model__min_samples_leaf": [20, 50]},
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {"model__n_estimators": [80, 150], "model__learning_rate": [0.02, 0.05], "model__max_depth": [2, 3], "model__min_samples_leaf": [25]},
        ),
    }

    best_params_log = {}
    for name, (estimator, grid) in ml_specs.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(numeric_cols)),
            ("model", estimator),
        ])
        gs = GridSearchCV(pipe, grid, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        t0 = time.perf_counter()
        gs.fit(X_train, y_train)
        fit_t = time.perf_counter() - t0
        best_model = gs.best_estimator_
        tuned_estimators[name] = best_model
        best_params_log[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}

        train_pred = best_model.predict(X_train)
        t1 = time.perf_counter()
        val_pred = best_model.predict(X_val)
        inf_ms = (time.perf_counter() - t1) * 1000.0
        val_preds[name] = val_pred

        m_tr = evaluate_return_metrics(y_train, train_pred, train_df["SPY_Close"].values, train_df["Target_Next_Close"].values)
        m_va = evaluate_return_metrics(y_val, val_pred, val_df["SPY_Close"].values, val_df["Target_Next_Close"].values)
        val_rows.append({
            "Model": name,
            "Train_Ret_RMSE": m_tr["Ret_RMSE_Pct"],
            **m_va,
            "Fit_Time_s": round(fit_t, 3),
            "Inf_Time_ms": round(inf_ms, 2),
        })

    val_table = pd.DataFrame(val_rows).sort_values("Ret_RMSE_Pct").reset_index(drop=True)
    val_table.to_csv(TABLES_DIR / "task_a_validation_comparison.csv", index=False)
    print("\nValidation Results (Task A - Next-Day Return & Price):")
    print(val_table.to_string(index=False))

    # Select best non-naive ML/statistical model + overall best model on Validation
    best_overall_name = str(val_table.iloc[0]["Model"])
    non_naive_df = val_table[~val_table["Model"].isin(["Naive Random Walk", "Historical Drift"])]
    best_ml_name = str(non_naive_df.iloc[0]["Model"])

    # Retrain top models on Train + Validation and evaluate ONCE on held-out Test
    test_rows = []
    test_preds = pd.DataFrame(index=test_df.index)
    test_preds["SPY_Close"] = test_df["SPY_Close"].values
    test_preds["Actual_Next_Close"] = test_df["Target_Next_Close"].values
    test_preds["Actual_Next_Ret_Pct"] = y_test
    test_preds["VIX_Regime"] = test_df["VIX_Regime"].values

    # Naive Random Walk on Test
    rw_test = np.zeros_like(y_test)
    test_preds["Pred_Ret_Naive_RW"] = rw_test
    test_preds["Pred_Close_Naive_RW"] = test_df["SPY_Close"].values
    test_rows.append({"Model": "Naive Random Walk", **evaluate_return_metrics(y_test, rw_test, test_df["SPY_Close"].values, test_df["Target_Next_Close"].values)})

    # Historical Drift on Test (fit on Train+Val)
    drift_tv = float(np.mean(y_tv))
    drift_test = np.full_like(y_test, drift_tv)
    test_preds["Pred_Ret_Drift"] = drift_test
    test_preds["Pred_Close_Drift"] = test_df["SPY_Close"].values * np.exp(drift_test / 100.0)
    test_rows.append({"Model": "Historical Drift", **evaluate_return_metrics(y_test, drift_test, test_df["SPY_Close"].values, test_df["Target_Next_Close"].values)})

    # ARIMA(1,0,1) on Test (fit on Train+Val)
    tv_series = pd.concat([train_df["SPY_LogRet"], val_df["SPY_LogRet"]]) * 100.0
    arima_test_pred, _, _ = arima_one_step_forecast(tv_series, test_df["Target_Next_LogRet_Pct"], order=(1, 0, 1))
    test_preds["Pred_Ret_ARIMA"] = arima_test_pred
    test_preds["Pred_Close_ARIMA"] = test_df["SPY_Close"].values * np.exp(arima_test_pred / 100.0)
    test_rows.append({"Model": "ARIMA(1,0,1)", **evaluate_return_metrics(y_test, arima_test_pred, test_df["SPY_Close"].values, test_df["Target_Next_Close"].values)})

    # Retrain best ML model (and Ridge) on Train+Val -> Test
    for ml_name in dict.fromkeys([best_ml_name, "Ridge Regression"]):
        if ml_name in tuned_estimators:
            model_tv = tuned_estimators[ml_name]
            model_tv.fit(X_tv, y_tv)
            pred_t = model_tv.predict(X_test)
            safe_col = ml_name.replace(" ", "_")
            test_preds[f"Pred_Ret_{safe_col}"] = pred_t
            test_preds[f"Pred_Close_{safe_col}"] = test_df["SPY_Close"].values * np.exp(pred_t / 100.0)
            test_rows.append({"Model": ml_name, **evaluate_return_metrics(y_test, pred_t, test_df["SPY_Close"].values, test_df["Target_Next_Close"].values)})

    test_table = pd.DataFrame(test_rows).drop_duplicates(subset=["Model"]).sort_values("Ret_RMSE_Pct").reset_index(drop=True)
    test_table.to_csv(TABLES_DIR / "task_a_test_evaluation.csv", index=False)
    print("\nHeld-Out Test Results (Task A - H2 2024 to 2025):")
    print(test_table.to_string(index=False))

    # Bootstrap 95% CI: Best ML vs Naive Random Walk on Test Return RMSE
    best_ml_col = f"Pred_Ret_{best_ml_name.replace(' ', '_')}" if best_ml_name != "ARIMA(1,0,1)" else "Pred_Ret_ARIMA"
    boot_diff_rw = moving_block_bootstrap_ci(
        y_test,
        test_preds[best_ml_col].values,
        rw_test,
        metric_fn=rmse,
        block_size=5,
        n_boot=1000,
    )
    boot_rw_rmse = moving_block_bootstrap_ci(y_test, rw_test, None, metric_fn=rmse, block_size=5, n_boot=1000)

    test_preds.to_csv(DATA_PROCESSED_DIR / "task_a_test_predictions.csv")

    summary = {
        "best_validation_overall": best_overall_name,
        "best_validation_ml_or_stat": best_ml_name,
        "best_hyperparameters": best_params_log,
        "validation_table": val_table.to_dict(orient="records"),
        "test_table": test_table.to_dict(orient="records"),
        "bootstrap_test_rw_rmse": boot_rw_rmse,
        "bootstrap_test_best_ml_minus_rw_rmse": boot_diff_rw,
    }
    return summary, test_preds


def run_task_b_volatility(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    numeric_cols: list[str],
) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Task B: Forward 5-Day Realized Volatility Forecasting (Risk Modeling)."""
    print("\n" + "=" * 72)
    print("TASK B: Forward 5-Day (t+1..t+5) Realized Volatility Forecasting")
    print("=" * 72)

    X_train, y_train = train_df[feature_cols], train_df["Target_Fwd_RV5"].values
    X_val, y_val = val_df[feature_cols], val_df["Target_Fwd_RV5"].values
    X_tv = pd.concat([train_df, val_df])[feature_cols]
    y_tv = pd.concat([train_df, val_df])["Target_Fwd_RV5"].values
    X_test, y_test = test_df[feature_cols], test_df["Target_Fwd_RV5"].values

    tscv = TimeSeriesSplit(n_splits=5)
    ewma_full = compute_ewma_vol(full_df["SPY_LogRet"], lam=0.94)

    val_rows = []
    val_preds = {}
    tuned_estimators = {}

    # 1. Naive Persistence Baseline (Next 5d RV = Current 5d RV)
    p_tr = train_df["RV_5d"].values
    p_va = val_df["RV_5d"].values
    val_preds["Naive Persistence (RV_5d)"] = p_va
    val_rows.append({
        "Model": "Naive Persistence (RV_5d)",
        "Train_RMSE": evaluate_vol_metrics(y_train, p_tr)["RMSE"],
        **evaluate_vol_metrics(y_val, p_va),
        "Fit_Time_s": 0.0,
        "Inf_Time_ms": 0.01,
    })

    # 2. VIX Implied Volatility Baseline (Direct VIX level)
    vix_tr = train_df["VIX_Close"].values
    vix_va = val_df["VIX_Close"].values
    val_preds["VIX Implied Baseline"] = vix_va
    val_rows.append({
        "Model": "VIX Implied Baseline",
        "Train_RMSE": evaluate_vol_metrics(y_train, vix_tr)["RMSE"],
        **evaluate_vol_metrics(y_val, vix_va),
        "Fit_Time_s": 0.0,
        "Inf_Time_ms": 0.01,
    })

    # 3. RiskMetrics EWMA (lambda=0.94)
    ewma_tr = ewma_full.loc[train_df.index].values
    ewma_va = ewma_full.loc[val_df.index].values
    val_preds["RiskMetrics EWMA (0.94)"] = ewma_va
    val_rows.append({
        "Model": "RiskMetrics EWMA (0.94)",
        "Train_RMSE": evaluate_vol_metrics(y_train, ewma_tr)["RMSE"],
        **evaluate_vol_metrics(y_val, ewma_va),
        "Fit_Time_s": 0.002,
        "Inf_Time_ms": 0.05,
    })

    # 4. HAR-RV Econometric Benchmark (Corsi 2009: RV_1d, RV_5d, RV_22d)
    har_cols = ["RV_1d", "RV_5d", "RV_22d"]
    har_model = LinearRegression()
    t0 = time.perf_counter()
    har_model.fit(train_df[har_cols], y_train)
    fit_t = time.perf_counter() - t0
    t1 = time.perf_counter()
    har_va = np.clip(har_model.predict(val_df[har_cols]), 1.0, None)
    inf_ms = (time.perf_counter() - t1) * 1000.0
    har_tr = np.clip(har_model.predict(train_df[har_cols]), 1.0, None)
    val_preds["HAR-RV (Corsi 2009)"] = har_va
    val_rows.append({
        "Model": "HAR-RV (Corsi 2009)",
        "Train_RMSE": evaluate_vol_metrics(y_train, har_tr)["RMSE"],
        **evaluate_vol_metrics(y_val, har_va),
        "Fit_Time_s": round(fit_t, 4),
        "Inf_Time_ms": round(inf_ms, 2),
    })

    # 5. Tuned ML Models on Full Engineered Feature Set (strictly leak-free Pipeline + TimeSeriesSplit)
    # Use log-transformed target internally? Let's compare both linear Ridge and log-target Ridge, plus RF and GBR!
    ml_specs = {
        "Ridge Regression": (
            Ridge(),
            {"model__alpha": [1.0, 10.0, 50.0, 200.0, 1000.0]},
        ),
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "model__n_estimators": [200],
                "model__max_depth": [4, 6, 8],
                "model__min_samples_leaf": [10, 25],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "model__n_estimators": [100, 200],
                "model__learning_rate": [0.03, 0.06],
                "model__max_depth": [2, 3],
                "model__min_samples_leaf": [15, 30],
                "model__subsample": [0.8],
            },
        ),
    }

    best_params_log = {}
    for name, (estimator, grid) in ml_specs.items():
        pipe = Pipeline([
            ("prep", build_preprocessor(numeric_cols)),
            ("model", estimator),
        ])
        gs = GridSearchCV(pipe, grid, cv=tscv, scoring="neg_root_mean_squared_error", n_jobs=-1)
        t0 = time.perf_counter()
        gs.fit(X_train, y_train)
        fit_t = time.perf_counter() - t0
        best_model = gs.best_estimator_
        tuned_estimators[name] = best_model
        best_params_log[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}

        tr_pred = np.clip(best_model.predict(X_train), 1.0, None)
        t1 = time.perf_counter()
        va_pred = np.clip(best_model.predict(X_val), 1.0, None)
        inf_ms = (time.perf_counter() - t1) * 1000.0
        val_preds[name] = va_pred

        val_rows.append({
            "Model": name,
            "Train_RMSE": evaluate_vol_metrics(y_train, tr_pred)["RMSE"],
            **evaluate_vol_metrics(y_val, va_pred),
            "Fit_Time_s": round(fit_t, 3),
            "Inf_Time_ms": round(inf_ms, 2),
        })

    val_table = pd.DataFrame(val_rows).sort_values("RMSE").reset_index(drop=True)
    val_table.to_csv(TABLES_DIR / "task_b_validation_comparison.csv", index=False)
    print("\nValidation Results (Task B - 5-Day Forward Realized Volatility %):")
    print(val_table.to_string(index=False))

    # Select winning model strictly from Validation RMSE
    winner_name = str(val_table.iloc[0]["Model"])
    print(f"\nSelected Task B Winner (by Validation RMSE): {winner_name}")

    # Retrain all comparable models on Train + Validation and evaluate ONCE on held-out Test
    test_preds = pd.DataFrame(index=test_df.index)
    test_preds["Actual_Fwd_RV5"] = y_test
    test_preds["SPY_Close"] = test_df["SPY_Close"].values
    test_preds["Target_Next_LogRet_Pct"] = test_df["Target_Next_LogRet_Pct"].values
    test_preds["VIX_Close"] = test_df["VIX_Close"].values
    test_preds["VIX_Regime"] = test_df["VIX_Regime"].values
    test_preds["Trend_Regime"] = test_df["Trend_Regime"].values

    test_rows = []
    # Baselines
    naive_te = test_df["RV_5d"].values
    test_preds["Pred_Naive_RV5"] = naive_te
    test_rows.append({"Model": "Naive Persistence (RV_5d)", **evaluate_vol_metrics(y_test, naive_te)})

    vix_te = test_df["VIX_Close"].values
    test_preds["Pred_VIX"] = vix_te
    test_rows.append({"Model": "VIX Implied Baseline", **evaluate_vol_metrics(y_test, vix_te)})

    ewma_te = ewma_full.loc[test_df.index].values
    test_preds["Pred_EWMA"] = ewma_te
    test_rows.append({"Model": "RiskMetrics EWMA (0.94)", **evaluate_vol_metrics(y_test, ewma_te)})

    # Retrain HAR-RV on Train + Val
    har_tv = LinearRegression().fit(pd.concat([train_df, val_df])[har_cols], y_tv)
    har_te = np.clip(har_tv.predict(test_df[har_cols]), 1.0, None)
    test_preds["Pred_HAR_RV"] = har_te
    test_rows.append({"Model": "HAR-RV (Corsi 2009)", **evaluate_vol_metrics(y_test, har_te)})

    # Retrain all tuned ML models on Train + Val for transparent test reporting
    retrained_ml = {}
    for name, est in tuned_estimators.items():
        est.fit(X_tv, y_tv)
        retrained_ml[name] = est
        pred_te = np.clip(est.predict(X_test), 1.0, None)
        col_key = f"Pred_{name.replace(' ', '_')}"
        test_preds[col_key] = pred_te
        test_rows.append({"Model": name, **evaluate_vol_metrics(y_test, pred_te)})

    test_table = pd.DataFrame(test_rows).sort_values("RMSE").reset_index(drop=True)
    test_table.to_csv(TABLES_DIR / "task_b_test_evaluation.csv", index=False)
    print("\nHeld-Out Test Results (Task B - H2 2024 to 2025):")
    print(test_table.to_string(index=False))

    # Map winner prediction column
    winner_col_map = {
        "Ridge Regression": "Pred_Ridge_Regression",
        "Random Forest": "Pred_Random_Forest",
        "Gradient Boosting": "Pred_Gradient_Boosting",
        "HAR-RV (Corsi 2009)": "Pred_HAR_RV",
    }
    winner_col = winner_col_map[winner_name]
    winner_te = test_preds[winner_col].values

    # Also save Train+Val fitted predictions for visualization continuity
    val_preds_df = pd.DataFrame(index=val_df.index)
    val_preds_df["Actual_Fwd_RV5"] = y_val
    val_preds_df["Pred_Naive_RV5"] = val_preds["Naive Persistence (RV_5d)"]
    val_preds_df["Pred_HAR_RV"] = val_preds["HAR-RV (Corsi 2009)"]
    val_preds_df["Pred_Winner"] = val_preds[winner_name]
    val_preds_df.to_csv(DATA_PROCESSED_DIR / "task_b_val_predictions.csv")
    test_preds.to_csv(DATA_PROCESSED_DIR / "task_b_test_predictions.csv")

    # -------------------------------------------------------------------------
    # Block-Bootstrap 95% Confidence Intervals on Test
    # -------------------------------------------------------------------------
    boot_results = {
        "winner_rmse": moving_block_bootstrap_ci(y_test, winner_te, None, rmse, block_size=5, n_boot=1000),
        "naive_rmse": moving_block_bootstrap_ci(y_test, naive_te, None, rmse, block_size=5, n_boot=1000),
        "har_rmse": moving_block_bootstrap_ci(y_test, har_te, None, rmse, block_size=5, n_boot=1000),
        "winner_minus_naive_rmse": moving_block_bootstrap_ci(y_test, winner_te, naive_te, rmse, block_size=5, n_boot=1000),
        "winner_minus_har_rmse": moving_block_bootstrap_ci(y_test, winner_te, har_te, rmse, block_size=5, n_boot=1000),
        "winner_minus_vix_rmse": moving_block_bootstrap_ci(y_test, winner_te, vix_te, rmse, block_size=5, n_boot=1000),
        "winner_minus_naive_mae": moving_block_bootstrap_ci(
            y_test, winner_te, naive_te, lambda a, b: float(mean_absolute_error(a, b)), block_size=5, n_boot=1000
        ),
    }

    # -------------------------------------------------------------------------
    # Slice-Based Error Analysis on Test (by VIX Regime & Trend Regime)
    # -------------------------------------------------------------------------
    slice_rows = []
    for slice_col in ["VIX_Regime", "Trend_Regime"]:
        for group_val, grp in test_preds.groupby(slice_col):
            if len(grp) == 0:
                continue
            y_g = grp["Actual_Fwd_RV5"].values
            w_g = grp[winner_col].values
            n_g = grp["Pred_Naive_RV5"].values
            h_g = grp["Pred_HAR_RV"].values
            slice_rows.append({
                "Slice_Type": slice_col,
                "Regime": str(group_val),
                "N_Days": int(len(grp)),
                "Mean_Actual_RV5": round(float(np.mean(y_g)), 2),
                "Naive_RMSE": round(rmse(y_g, n_g), 2),
                "HAR_RV_RMSE": round(rmse(y_g, h_g), 2),
                "Winner_RMSE": round(rmse(y_g, w_g), 2),
                "Winner_MAE": round(float(mean_absolute_error(y_g, w_g)), 2),
                "Winner_Bias": round(float(np.mean(w_g - y_g)), 2),
                "RMSE_Gain_vs_Naive_Pct": round((1.0 - rmse(y_g, w_g) / rmse(y_g, n_g)) * 100.0, 1),
            })
    slice_df = pd.DataFrame(slice_rows)
    slice_df.to_csv(TABLES_DIR / "task_b_regime_slice_analysis.csv", index=False)
    print("\nSlice-Based Error Analysis (Test Set by Market Regime):")
    print(slice_df.to_string(index=False))

    # -------------------------------------------------------------------------
    # Interpretability: Permutation Importance on Held-Out Test Set
    # -------------------------------------------------------------------------
    winner_est = retrained_ml[winner_name]
    perm = permutation_importance(
        winner_est,
        X_test,
        y_test,
        scoring="neg_root_mean_squared_error",
        n_repeats=25,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "RMSE_Increase_Mean": perm.importances_mean,
        "RMSE_Increase_Std": perm.importances_std,
    }).sort_values("RMSE_Increase_Mean", ascending=False).reset_index(drop=True)
    imp_df.to_csv(TABLES_DIR / "task_b_feature_importance.csv", index=False)

    # -------------------------------------------------------------------------
    # Applied Risk Management Demo: Volatility-Targeted Portfolio Sizing (Test)
    # -------------------------------------------------------------------------
    # Target 12% annualized volatility, capped at 1.25x leverage (realistic institutional constraint)
    target_vol = 12.0
    next_simple_ret = np.exp(test_preds["Target_Next_LogRet_Pct"].values / 100.0) - 1.0
    weights = np.clip(target_vol / winner_te, 0.20, 1.25)
    # Include simple 2 bps turnover transaction cost per day for realism
    weight_changes = np.abs(np.diff(weights, prepend=weights[0]))
    strat_ret = weights * next_simple_ret - weight_changes * 0.0002

    def portfolio_stats(r: np.ndarray) -> dict:
        eq = np.cumprod(1.0 + r)
        dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0
        ann_ret = (eq[-1] ** (TRADING_DAYS_PER_YEAR / len(r)) - 1.0) * 100.0
        ann_vol = float(np.std(r, ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)
        sharpe = float(ann_ret / ann_vol) if ann_vol > 0 else 0.0
        return {
            "Total_Return_Pct": round((eq[-1] - 1.0) * 100.0, 2),
            "Ann_Return_Pct": round(float(ann_ret), 2),
            "Ann_Vol_Pct": round(ann_vol, 2),
            "Sharpe_Ratio": round(sharpe, 2),
            "Max_Drawdown_Pct": round(float(dd.min()), 2),
            "Calmar_Ratio": round(float(ann_ret / abs(dd.min())), 2) if dd.min() < 0 else 0.0,
        }

    vol_target_demo = {
        "target_vol_pct": target_vol,
        "leverage_bounds": [0.20, 1.25],
        "tx_cost_bps": 2.0,
        "avg_exposure": round(float(np.mean(weights)), 3),
        "avg_daily_turnover_pct": round(float(np.mean(weight_changes) * 100.0), 2),
        "buy_and_hold_spy": portfolio_stats(next_simple_ret),
        "vol_targeted_spy": portfolio_stats(strat_ret),
    }
    test_preds["VolTarget_Weight"] = weights
    test_preds["BH_Equity"] = np.cumprod(1.0 + next_simple_ret)
    test_preds["VolTarget_Equity"] = np.cumprod(1.0 + strat_ret)
    test_preds.to_csv(DATA_PROCESSED_DIR / "task_b_test_predictions.csv")

    print("\nApplied Risk Management Backtest on Held-Out Test (H2 2024 - 2025):")
    print(f"  Buy & Hold SPY:    {vol_target_demo['buy_and_hold_spy']}")
    print(f"  Vol-Targeted SPY:  {vol_target_demo['vol_targeted_spy']}")

    summary = {
        "selected_winner": winner_name,
        "winner_pred_col": winner_col,
        "best_hyperparameters": best_params_log,
        "har_rv_coefficients": {
            "intercept": round(float(har_tv.intercept_), 4),
            **{col: round(float(coef), 4) for col, coef in zip(har_cols, har_tv.coef_)},
        },
        "validation_table": val_table.to_dict(orient="records"),
        "test_table": test_table.to_dict(orient="records"),
        "bootstrap_cis": boot_results,
        "regime_slices": slice_rows,
        "top_10_features": imp_df.head(10).round(4).to_dict(orient="records"),
        "vol_target_demo": vol_target_demo,
    }
    return summary, test_preds, slice_df, imp_df


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(FEATURES_PATH, parse_dates=["Date"], index_col="Date").sort_index()
    feature_cols = [c for c in df.columns if c not in META_COLS]
    numeric_cols = [c for c in feature_cols if c not in CATEGORICAL_COLS]

    train_df = df[df["Split"] == "Train"].copy()
    val_df = df[df["Split"] == "Validation"].copy()
    test_df = df[df["Split"] == "Test"].copy()

    task_a_summary, _ = run_task_a_returns(train_df, val_df, test_df, feature_cols, numeric_cols)
    task_b_summary, _, _, _ = run_task_b_volatility(df, train_df, val_df, test_df, feature_cols, numeric_cols)

    results = {
        "n_features": len(feature_cols),
        "numeric_features": len(numeric_cols),
        "categorical_features": CATEGORICAL_COLS,
        "split_sizes": {
            "Train": int(len(train_df)),
            "Validation": int(len(val_df)),
            "Test": int(len(test_df)),
        },
        "task_a_returns": task_a_summary,
        "task_b_volatility": task_b_summary,
    }
    with open(MODEL_RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved complete model evaluation results to {MODEL_RESULTS_PATH}")


if __name__ == "__main__":
    main()
