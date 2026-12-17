"""Step 2: Exploratory Data Analysis, Stationarity Diagnostics, and Anomaly Detection.

Audits the raw market dataset, handles missing bond-holiday observations causally,
runs formal stationarity (ADF, KPSS) and autocorrelation (Ljung-Box) tests,
detects return anomalies, evaluates calendar seasonality & cross-market correlations,
and saves high-resolution EDA visualizations and summary statistics.
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.stattools import acf, adfuller, kpss

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (
    DATA_PROCESSED_DIR,
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    RAW_DATA_PATH,
    TABLES_DIR,
    TRADING_DAYS_PER_YEAR,
    TRAIN_END,
    VAL_END,
    VOL_HORIZON,
)

# Consistent publication-quality styling
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.framealpha": 0.9,
})


def run_stationarity_tests(series: pd.Series, name: str) -> dict:
    """Run Augmented Dickey-Fuller (H0: unit root) and KPSS (H0: stationary) tests."""
    s = series.dropna()
    adf_stat, adf_p, adf_lags, _, adf_crit, _ = adfuller(s, autolag="AIC", result_object=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kpss_stat, kpss_p, kpss_lags, kpss_crit = kpss(s, regression="c", nlags="auto")

    if adf_p < 0.05 and kpss_p >= 0.05:
        verdict = "Stationary I(0)"
    elif adf_p >= 0.05 and kpss_p < 0.05:
        verdict = "Non-stationary I(1)"
    else:
        verdict = "Trend/Borderline stationary"

    return {
        "series": name,
        "adf_stat": round(float(adf_stat), 4),
        "adf_pvalue": float(adf_p),
        "adf_lags": int(adf_lags),
        "kpss_stat": round(float(kpss_stat), 4),
        "kpss_pvalue": float(kpss_p),
        "kpss_lags": int(kpss_lags),
        "verdict": verdict,
    }


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DATA_PATH, parse_dates=["Date"], index_col="Date").sort_index()

    # 1. Data Integrity & Missingness Audit
    missing_dates = {
        col: [str(d.date()) for d in df.index[df[col].isna()]]
        for col in df.columns
        if df[col].isna().any()
    }
    invalid_ohlc = int(
        (
            (df["SPY_High"] < df["SPY_Low"])
            | (df["SPY_Close"] <= 0)
            | (df["SPY_Volume"] <= 0)
            | (df["VIX_Close"] <= 0)
        ).sum()
    )
    duplicate_dates = int(df.index.duplicated().sum())

    # Causal forward-fill for bond-market holiday missing TNX_Close (uses strictly t-1)
    df_clean = df.ffill()
    assert df_clean.isna().sum().sum() == 0, "Unexpected residual NaNs after causal ffill."

    # 2. Core Financial Series
    df_clean["SPY_LogRet"] = np.log(df_clean["SPY_Close"] / df_clean["SPY_Close"].shift(1))
    df_clean["SPY_SimpleRet"] = df_clean["SPY_Close"].pct_change()
    df_clean["QQQ_LogRet"] = np.log(df_clean["QQQ_Close"] / df_clean["QQQ_Close"].shift(1))
    df_clean["GLD_LogRet"] = np.log(df_clean["GLD_Close"] / df_clean["GLD_Close"].shift(1))
    df_clean["VIX_Diff"] = df_clean["VIX_Close"].diff()
    df_clean["TNX_Diff"] = df_clean["TNX_Close"].diff()

    # Running drawdown
    cum_max = df_clean["SPY_Close"].cummax()
    df_clean["Drawdown_Pct"] = (df_clean["SPY_Close"] / cum_max - 1.0) * 100.0

    # Trailing 5-day and 21-day annualized realized volatility (%)
    df_clean["RV_5d"] = (
        df_clean["SPY_LogRet"].rolling(VOL_HORIZON).std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
        * 100.0
    )
    df_clean["RV_21d"] = (
        df_clean["SPY_LogRet"].rolling(21).std()
        * np.sqrt(TRADING_DAYS_PER_YEAR)
        * 100.0
    )

    ret = df_clean["SPY_LogRet"].dropna()
    n_years = (df_clean.index.max() - df_clean.index.min()).days / 365.25
    total_return_pct = (df_clean["SPY_Close"].iloc[-1] / df_clean["SPY_Close"].iloc[0] - 1.0) * 100.0
    cagr_pct = ((df_clean["SPY_Close"].iloc[-1] / df_clean["SPY_Close"].iloc[0]) ** (1.0 / n_years) - 1.0) * 100.0
    ann_vol_pct = float(ret.std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0)
    mean_rf_pct = float(df_clean["TNX_Close"].mean())
    sharpe_excess = float((cagr_pct - mean_rf_pct) / ann_vol_pct)
    max_dd_pct = float(df_clean["Drawdown_Pct"].min())
    max_dd_date = str(df_clean["Drawdown_Pct"].idxmin().date())

    jb_stat, jb_p = stats.jarque_bera(ret)
    skew_val = float(stats.skew(ret))
    kurt_val = float(stats.kurtosis(ret))  # excess kurtosis

    # 3. Stationarity & Autocorrelation Tests
    stationarity_results = [
        run_stationarity_tests(df_clean["SPY_Close"], "SPY_Close (Raw Price)"),
        run_stationarity_tests(df_clean["SPY_LogRet"], "SPY_LogRet (Daily Log Return)"),
        run_stationarity_tests(df_clean["RV_5d"], "RV_5d (5-Day Realized Volatility %)"),
        run_stationarity_tests(df_clean["VIX_Close"], "VIX_Close (Implied Volatility)"),
    ]
    pd.DataFrame(stationarity_results).to_csv(TABLES_DIR / "stationarity_tests.csv", index=False)

    lb_ret = acorr_ljungbox(ret, lags=[5, 10, 20], return_df=True)
    lb_sq = acorr_ljungbox(ret ** 2, lags=[5, 10, 20], return_df=True)
    ljung_box_summary = {
        "returns": {
            f"lag_{lag}": {"stat": round(float(lb_ret.loc[lag, "lb_stat"]), 2), "pvalue": float(lb_ret.loc[lag, "lb_pvalue"])}
            for lag in [5, 10, 20]
        },
        "squared_returns": {
            f"lag_{lag}": {"stat": round(float(lb_sq.loc[lag, "lb_stat"]), 2), "pvalue": float(lb_sq.loc[lag, "lb_pvalue"])}
            for lag in [5, 10, 20]
        },
    }

    # 4. Anomaly Detection (|z-score| > 3.5)
    z_scores = (ret - ret.mean()) / ret.std()
    anomalies_mask = z_scores.abs() > 3.5
    anomalies = pd.DataFrame({
        "Date": ret.index[anomalies_mask].strftime("%Y-%m-%d"),
        "SPY_Close": df_clean.loc[ret.index[anomalies_mask], "SPY_Close"].round(2).values,
        "Daily_Return_Pct": (df_clean.loc[ret.index[anomalies_mask], "SPY_SimpleRet"] * 100).round(2).values,
        "Z_Score": z_scores[anomalies_mask].round(2).values,
        "VIX_Close": df_clean.loc[ret.index[anomalies_mask], "VIX_Close"].round(2).values,
    }).sort_values("Z_Score", key=lambda s: s.abs(), ascending=False)
    anomalies.to_csv(TABLES_DIR / "return_anomalies.csv", index=False)

    # 5. Seasonality & Cross-Asset Correlation
    monthly = df_clean.dropna(subset=["SPY_LogRet"]).copy()
    monthly["Month"] = monthly.index.month
    monthly_stats = monthly.groupby("Month").agg(
        Ann_Return_Pct=("SPY_LogRet", lambda s: s.mean() * TRADING_DAYS_PER_YEAR * 100.0),
        Ann_Vol_Pct=("SPY_LogRet", lambda s: s.std() * np.sqrt(TRADING_DAYS_PER_YEAR) * 100.0),
        Trading_Days=("SPY_LogRet", "count"),
    )
    month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly_stats.index = month_names
    monthly_stats.round(2).to_csv(TABLES_DIR / "monthly_seasonality.csv")

    corr_cols = ["SPY_LogRet", "QQQ_LogRet", "GLD_LogRet", "VIX_Diff", "TNX_Diff"]
    corr_labels = ["SPY Ret", "QQQ Ret", "GLD Ret", "ΔVIX", "Δ10Y Yield"]
    corr_matrix = df_clean[corr_cols].dropna().corr()
    corr_matrix.index = corr_labels
    corr_matrix.columns = corr_labels
    corr_matrix.round(3).to_csv(TABLES_DIR / "cross_asset_correlations.csv")

    # -------------------------------------------------------------------------
    # FIGURE 1: Price History, Splits, Daily Returns + Anomalies, and Drawdown
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(3, 1, figsize=(13, 10.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.4, 1.2]})
    train_dt = pd.Timestamp(TRAIN_END)
    val_dt = pd.Timestamp(VAL_END)

    # Panel A: SPY Price + SMAs + Split Shading
    ax = axes[0]
    ax.plot(df_clean.index, df_clean["SPY_Close"], color="#1f4e79", lw=1.6, label="SPY Adj. Close")
    ax.plot(df_clean.index, df_clean["SPY_Close"].rolling(50).mean(), color="#e67e22", lw=1.1, alpha=0.85, label="50-Day SMA")
    ax.plot(df_clean.index, df_clean["SPY_Close"].rolling(200).mean(), color="#c0392b", lw=1.2, ls="--", alpha=0.85, label="200-Day SMA")
    ax.axvspan(df_clean.index.min(), train_dt, color="#2980b9", alpha=0.06, label="Train (2016–2022)")
    ax.axvspan(train_dt, val_dt, color="#f39c12", alpha=0.09, label="Validation (2023–H1 2024)")
    ax.axvspan(val_dt, df_clean.index.max(), color="#27ae60", alpha=0.09, label="Test (H2 2024–2025)")
    ax.axvline(train_dt, color="#7f8c8d", ls=":", lw=1.2)
    ax.axvline(val_dt, color="#7f8c8d", ls=":", lw=1.2)
    ax.set_ylabel("Adjusted Close (USD)")
    ax.set_title("S&P 500 ETF (SPY): 10-Year Price Trajectory, Moving Averages & Chronological Splits")
    ax.legend(loc="upper left", ncol=3, fontsize=8.5)

    # Panel B: Daily Log Returns & Anomalies
    ax = axes[1]
    ax.plot(ret.index, ret * 100.0, color="#34495e", lw=0.75, alpha=0.85, label="Daily Log Return (%)")
    anom_dates = pd.to_datetime(anomalies["Date"])
    ax.scatter(
        anom_dates,
        ret.loc[anom_dates] * 100.0,
        color="#e74c3c",
        s=26,
        zorder=5,
        label=f"Extreme Shocks (|z| > 3.5, n={len(anomalies)})",
    )
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    ax.axvline(train_dt, color="#7f8c8d", ls=":", lw=1.2)
    ax.axvline(val_dt, color="#7f8c8d", ls=":", lw=1.2)
    ax.set_ylabel("Log Return (%)")
    ax.set_title("Daily Log Returns with Statistical Anomaly Detection (Volatility Clustering Visible)")
    ax.legend(loc="lower left", fontsize=8.5)

    # Panel C: Underwater Drawdown
    ax = axes[2]
    ax.fill_between(df_clean.index, df_clean["Drawdown_Pct"], 0, color="#c0392b", alpha=0.35, label="Drawdown from Peak (%)")
    ax.plot(df_clean.index, df_clean["Drawdown_Pct"], color="#922b21", lw=1.0)
    ax.axvline(train_dt, color="#7f8c8d", ls=":", lw=1.2)
    ax.axvline(val_dt, color="#7f8c8d", ls=":", lw=1.2)
    ax.annotate(
        f"Max Drawdown: {max_dd_pct:.1f}%\n({max_dd_date})",
        xy=(pd.Timestamp(max_dd_date), max_dd_pct),
        xytext=(pd.Timestamp("2020-08-01"), max_dd_pct + 4),
        arrowprops={"arrowstyle": "->", "color": "#922b21", "lw": 1.0},
        fontsize=8.5,
        fontweight="bold",
        color="#922b21",
    )
    ax.set_ylabel("Drawdown (%)")
    ax.set_xlabel("Date")
    ax.set_title("Underwater Equity Curve (Drawdown from Running All-Time High)")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "01_price_returns_drawdown.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 2: Return Distribution, Q-Q Plot, and ACF (Returns vs Squared Returns)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Top-left: Histogram + Normal overlay
    ax = axes[0, 0]
    ret_pct = ret * 100.0
    sns.histplot(ret_pct, bins=70, stat="density", color="#2e86c1", alpha=0.6, edgecolor="white", lw=0.3, ax=ax, label="Observed Returns")
    x_grid = np.linspace(ret_pct.min(), ret_pct.max(), 300)
    ax.plot(x_grid, stats.norm.pdf(x_grid, ret_pct.mean(), ret_pct.std()), color="#c0392b", lw=2.0, ls="--", label="Fitted Gaussian")
    ax.set_xlim(-6, 6)
    ax.set_xlabel("Daily Log Return (%)")
    ax.set_ylabel("Density")
    ax.set_title(f"Return Distribution vs. Normal (Excess Kurtosis = {kurt_val:.2f})")
    ax.legend(fontsize=8.5)

    # Top-right: Normal Q-Q plot
    ax = axes[0, 1]
    (osm, osr), (slope, intercept, _) = stats.probplot(ret_pct, dist="norm")
    ax.scatter(osm, osr, s=12, alpha=0.65, color="#1f618d", label="Empirical Quantiles")
    ax.plot(osm, slope * osm + intercept, color="#c0392b", lw=1.8, ls="--", label="Normal Reference Line")
    ax.set_xlabel("Theoretical Normal Quantiles")
    ax.set_ylabel("Observed Return Quantiles (%)")
    ax.set_title("Normal Q-Q Plot (Heavy Left & Right Tails)")
    ax.legend(fontsize=8.5)

    # Bottom-left: ACF of Returns
    lags = np.arange(1, 26)
    conf = 1.96 / np.sqrt(len(ret))
    acf_ret = acf(ret, nlags=25, fft=True)[1:]
    acf_sq = acf(ret ** 2, nlags=25, fft=True)[1:]

    ax = axes[1, 0]
    ax.bar(lags, acf_ret, width=0.6, color="#2980b9", alpha=0.85)
    ax.axhline(conf, color="#c0392b", ls="--", lw=1.1, label="95% White-Noise Band")
    ax.axhline(-conf, color="#c0392b", ls="--", lw=1.1)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylim(-0.22, 0.55)
    ax.set_xlabel("Lag (Trading Days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("ACF of Daily Log Returns (Weak Linear Serial Dependence)")
    ax.legend(fontsize=8.5)

    # Bottom-right: ACF of Squared Returns
    ax = axes[1, 1]
    ax.bar(lags, acf_sq, width=0.6, color="#d35400", alpha=0.85)
    ax.axhline(conf, color="#c0392b", ls="--", lw=1.1, label="95% White-Noise Band")
    ax.axhline(-conf, color="#c0392b", ls="--", lw=1.1)
    ax.axhline(0, color="black", lw=0.7)
    ax.set_ylim(-0.22, 0.55)
    ax.set_xlabel("Lag (Trading Days)")
    ax.set_ylabel("Autocorrelation")
    ax.set_title("ACF of Squared Returns (Strong ARCH Volatility Clustering)")
    ax.legend(fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "02_distribution_and_acf.png", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # FIGURE 3: Cross-Market Correlations & Monthly Calendar Seasonality
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    ax = axes[0]
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Cross-Market Daily Return / Change Correlations")

    ax = axes[1]
    x = np.arange(len(month_names))
    colors = ["#27ae60" if v >= 0 else "#c0392b" for v in monthly_stats["Ann_Return_Pct"]]
    bars = ax.bar(x, monthly_stats["Ann_Return_Pct"], color=colors, alpha=0.85, label="Annualized Mean Return (%)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(month_names)
    ax.set_ylabel("Annualized Mean Return (%)", color="#2c3e50")
    ax.set_xlabel("Calendar Month")
    ax.set_title("SPY Monthly Seasonality: Mean Return vs. Realized Volatility")

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, monthly_stats["Ann_Vol_Pct"], color="#2c3e50", marker="o", lw=1.8, label="Annualized Volatility (%)")
    ax2.set_ylabel("Annualized Volatility (%)", color="#2c3e50")
    ax2.grid(False)

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "03_cross_market_and_seasonality.png", bbox_inches="tight")
    plt.close(fig)

    # Save structured EDA summary JSON for downstream reporting
    eda_summary = {
        "n_rows": int(len(df_clean)),
        "date_start": str(df_clean.index.min().date()),
        "date_end": str(df_clean.index.max().date()),
        "missing_dates_raw": missing_dates,
        "invalid_ohlc_rows": invalid_ohlc,
        "duplicate_dates": duplicate_dates,
        "spy_start_close": round(float(df_clean["SPY_Close"].iloc[0]), 2),
        "spy_end_close": round(float(df_clean["SPY_Close"].iloc[-1]), 2),
        "total_return_pct": round(float(total_return_pct), 2),
        "cagr_pct": round(float(cagr_pct), 2),
        "annualized_volatility_pct": round(ann_vol_pct, 2),
        "mean_10y_yield_pct": round(mean_rf_pct, 2),
        "sharpe_excess_vs_10y": round(sharpe_excess, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "max_drawdown_date": max_dd_date,
        "return_mean_daily_pct": round(float(ret.mean() * 100), 4),
        "return_std_daily_pct": round(float(ret.std() * 100), 4),
        "return_skewness": round(skew_val, 3),
        "return_excess_kurtosis": round(kurt_val, 2),
        "jarque_bera_stat": round(float(jb_stat), 1),
        "jarque_bera_pvalue": float(jb_p),
        "n_anomalies_z35": int(len(anomalies)),
        "top_5_anomalies": anomalies.head(5).to_dict(orient="records"),
        "stationarity_tests": stationarity_results,
        "ljung_box": ljung_box_summary,
        "best_month": {
            "month": str(monthly_stats["Ann_Return_Pct"].idxmax()),
            "ann_return_pct": round(float(monthly_stats["Ann_Return_Pct"].max()), 2),
        },
        "worst_month": {
            "month": str(monthly_stats["Ann_Return_Pct"].idxmin()),
            "ann_return_pct": round(float(monthly_stats["Ann_Return_Pct"].min()), 2),
        },
        "highest_vol_month": {
            "month": str(monthly_stats["Ann_Vol_Pct"].idxmax()),
            "ann_vol_pct": round(float(monthly_stats["Ann_Vol_Pct"].max()), 2),
        },
        "spy_vix_corr": round(float(corr_matrix.loc["SPY Ret", "ΔVIX"]), 3),
        "spy_qqq_corr": round(float(corr_matrix.loc["SPY Ret", "QQQ Ret"]), 3),
        "spy_gld_corr": round(float(corr_matrix.loc["SPY Ret", "GLD Ret"]), 3),
    }
    with open(EDA_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    print("EDA & Stationarity Diagnostics Complete!")
    print(f"  SPY 10-Yr Return: {total_return_pct:.2f}% | CAGR: {cagr_pct:.2f}% | Ann. Vol: {ann_vol_pct:.2f}%")
    print(f"  Max Drawdown: {max_dd_pct:.2f}% on {max_dd_date}")
    print(f"  Excess Kurtosis: {kurt_val:.2f} | Skewness: {skew_val:.3f} | Anomalies (|z|>3.5): {len(anomalies)}")
    print(f"  Raw Missing Dates: {missing_dates} | Invalid OHLC rows: {invalid_ohlc}")
    print("\nStationarity Tests:")
    for st in stationarity_results:
        print(f"  {st['series']:38s} | ADF p={st['adf_pvalue']:.4g} | KPSS p={st['kpss_pvalue']:.4g} -> {st['verdict']}")
    print("\nLjung-Box Test (Lag 10):")
    print(f"  Log Returns:         stat={ljung_box_summary['returns']['lag_10']['stat']}, p={ljung_box_summary['returns']['lag_10']['pvalue']:.4g}")
    print(f"  Squared Log Returns: stat={ljung_box_summary['squared_returns']['lag_10']['stat']}, p={ljung_box_summary['squared_returns']['lag_10']['pvalue']:.4g}")


if __name__ == "__main__":
    main()
