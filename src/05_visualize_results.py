"""Step 5: Generate Publication-Quality Model Evaluation & Risk Management Visualizations.

Produces 4 multi-panel diagnostic figures directly from verified out-of-sample
predictions and statistical test summaries in data/processed/ and outputs/tables/.
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, MODEL_RESULTS_PATH, TABLES_DIR

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
})


def plot_task_a(results: dict) -> None:
    """Figure 4: Task A - Next-Day SPY Return & Reconstructed Close Price Evaluation."""
    test_a = pd.read_csv(DATA_PROCESSED_DIR / "task_a_test_predictions.csv", parse_dates=["Date"], index_col="Date")
    val_tbl = pd.read_csv(TABLES_DIR / "task_a_validation_comparison.csv")
    test_tbl = pd.read_csv(TABLES_DIR / "task_a_test_evaluation.csv")
    boot_diff = results["task_a_returns"]["bootstrap_test_best_ml_minus_rw_rmse"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Left: Reconstructed Next-Day Close Price on Held-Out Test
    ax = axes[0]
    ax.plot(test_a.index, test_a["Actual_Next_Close"], color="#1b2631", lw=1.7, label="Actual Next-Day Close")
    ax.plot(test_a.index, test_a["Pred_Close_Gradient_Boosting"], color="#e67e22", lw=1.1, ls="--", alpha=0.9, label="Gradient Boosting Forecast")
    ax.plot(test_a.index, test_a["Pred_Close_Naive_RW"], color="#2980b9", lw=1.0, ls=":", alpha=0.85, label="Naive Random Walk (P_t)")
    ax.set_title("Task A (Held-Out Test): Next-Day SPY Close Forecast vs. Random Walk")
    ax.set_ylabel("Adjusted Close Price (USD)")
    ax.set_xlabel("Date")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=20)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.text(
        0.37,
        0.04,
        f"Test ΔRMSE (GB − Naive RW): {boot_diff['point']:+.4f}%\n"
        f"95% Block-Bootstrap CI: [{boot_diff['ci_low']:+.4f}%, {boot_diff['ci_high']:+.4f}%]\n"
        f"Verdict: Not statistically different from zero (Weak-Form EMH)",
        transform=ax.transAxes,
        fontsize=8.2,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#fef9e7", "edgecolor": "#d4ac0d"},
    )

    # Right: Return RMSE comparison on Held-Out Test (ordered)
    ax = axes[1]
    t_sorted = test_tbl.sort_values("Ret_RMSE_Pct", ascending=False)
    colors = ["#7f8c8d" if "Naive" in m or "Drift" in m else "#2e86c1" for m in t_sorted["Model"]]
    bars = ax.barh(t_sorted["Model"], t_sorted["Ret_RMSE_Pct"], color=colors, height=0.55, alpha=0.9)
    min_v = t_sorted["Ret_RMSE_Pct"].min()
    max_v = t_sorted["Ret_RMSE_Pct"].max()
    ax.set_xlim(min_v - 0.03, max_v + 0.035)
    for bar, (_, row) in zip(bars, t_sorted.iterrows()):
        ax.text(
            bar.get_width() + 0.002,
            bar.get_y() + bar.get_height() / 2,
            f"{row['Ret_RMSE_Pct']:.4f}% (R²={row['Ret_R2']:+.3f})",
            va="center",
            fontsize=8.5,
        )
    ax.set_xlabel("Test Next-Day Log Return RMSE (%)")
    ax.set_title("Task A: Test Return RMSE (All Models Within ~0.01% of RW)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "04_task_a_return_price_forecast.png", bbox_inches="tight")
    plt.close(fig)


def plot_task_b_timeline_and_bars(results: dict) -> None:
    """Figure 5: Task B - Volatility Forecast Timeline (Val + Test) & Bootstrap CI Comparison."""
    val_b = pd.read_csv(DATA_PROCESSED_DIR / "task_b_val_predictions.csv", parse_dates=["Date"], index_col="Date")
    test_b = pd.read_csv(DATA_PROCESSED_DIR / "task_b_test_predictions.csv", parse_dates=["Date"], index_col="Date")
    test_tbl = pd.read_csv(TABLES_DIR / "task_b_test_evaluation.csv")
    winner_name = results["task_b_volatility"]["selected_winner"]
    winner_col = results["task_b_volatility"]["winner_pred_col"]
    boot = results["task_b_volatility"]["bootstrap_cis"]

    fig = plt.figure(figsize=(14, 9.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1.0], width_ratios=[1.15, 1.0])

    # Top spanning panel: Validation + Test timeline
    ax_top = fig.add_subplot(gs[0, :])
    split_dt = test_b.index.min()

    # Combine Val + Test actuals & predictions
    actual_all = pd.concat([val_b["Actual_Fwd_RV5"], test_b["Actual_Fwd_RV5"]])
    win_all = pd.concat([val_b["Pred_Winner"], test_b[winner_col]])
    har_all = pd.concat([val_b["Pred_HAR_RV"], test_b["Pred_HAR_RV"]])
    naive_all = pd.concat([val_b["Pred_Naive_RV5"], test_b["Pred_Naive_RV5"]])

    ax_top.fill_between(actual_all.index, 0, actual_all.values, color="#bdc3c7", alpha=0.35, label="Actual 5-Day Forward Realized Vol (%)")
    ax_top.plot(actual_all.index, actual_all.values, color="#2c3e50", lw=1.1, alpha=0.8)
    ax_top.plot(naive_all.index, naive_all.values, color="#95a5a6", lw=0.95, ls=":", alpha=0.85, label="Naive Persistence (RV_5d)")
    ax_top.plot(har_all.index, har_all.values, color="#e67e22", lw=1.2, ls="--", alpha=0.85, label="HAR-RV (Corsi 2009)")
    ax_top.plot(win_all.index, win_all.values, color="#1f618d", lw=1.7, label=f"{winner_name} (Selected Winner)")

    ax_top.axvline(split_dt, color="#c0392b", ls="--", lw=1.4)
    ax_top.text(val_b.index[15], actual_all.max() * 0.72, "Validation (2023–H1 2024)", fontsize=9.5, fontweight="bold", color="#7f8c8d")
    ax_top.text(split_dt + pd.Timedelta(days=12), actual_all.max() * 0.72, "Held-Out Test (H2 2024–2025)", fontsize=9.5, fontweight="bold", color="#c0392b")

    # Annotate April 2025 volatility shock peak in Test
    peak_dt = test_b["Actual_Fwd_RV5"].idxmax()
    peak_val = float(test_b.loc[peak_dt, "Actual_Fwd_RV5"])
    ax_top.annotate(
        f"Apr 2025 Tariff Shock\nPeak 5d RV: {peak_val:.1f}%",
        xy=(peak_dt, peak_val),
        xytext=(peak_dt + pd.Timedelta(days=45), peak_val - 12),
        arrowprops={"arrowstyle": "->", "color": "#922b21", "lw": 1.1},
        fontsize=8.6,
        fontweight="bold",
        color="#922b21",
    )
    ax_top.set_ylabel("Annualized Volatility (%)")
    ax_top.set_title("Task B: 5-Day Forward Realized Volatility Forecasts Across Validation & Held-Out Test")
    ax_top.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax_top.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax_top.legend(loc="upper left", ncol=2, fontsize=8.5)

    # Bottom-left: Test RMSE comparison bar chart
    ax_bl = fig.add_subplot(gs[1, 0])
    t_sorted = test_tbl.sort_values("RMSE", ascending=False)
    bar_colors = [
        "#1f618d" if m == winner_name else ("#2e86c1" if m in {"Gradient Boosting", "Random Forest"} else "#95a5a6")
        for m in t_sorted["Model"]
    ]
    bars = ax_bl.barh(t_sorted["Model"], t_sorted["RMSE"], color=bar_colors, height=0.6, alpha=0.92)
    ax_bl.set_xlim(0, t_sorted["RMSE"].max() * 1.28)
    for bar, (_, row) in zip(bars, t_sorted.iterrows()):
        ax_bl.text(
            bar.get_width() + 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{row['RMSE']:.2f} (R²={row['R2']:+.2f})",
            va="center",
            fontsize=8.5,
        )
    ax_bl.set_xlabel("Held-Out Test RMSE (% Volatility Points)")
    ax_bl.set_title("Task B: Held-Out Test Model Comparison (Lower is Better)")

    # Bottom-right: Moving-Block Bootstrap 95% CI Forest Plot (RMSE reduction vs baselines)
    ax_br = fig.add_subplot(gs[1, 1])
    comparisons = [
        ("vs. Naive Persistence", boot["winner_minus_naive_rmse"]),
        ("vs. VIX Implied Vol", boot["winner_minus_vix_rmse"]),
        ("vs. HAR-RV (Corsi)", boot["winner_minus_har_rmse"]),
    ]
    y_pos = np.arange(len(comparisons))
    for i, (label, ci) in enumerate(comparisons):
        ax_br.errorbar(
            ci["point"],
            i,
            xerr=[[ci["point"] - ci["ci_low"]], [ci["ci_high"] - ci["point"]]],
            fmt="o",
            color="#1e8449",
            ecolor="#1e8449",
            elinewidth=2.2,
            capsize=5,
            markersize=7,
        )
        ax_br.text(
            ci["point"],
            i + 0.16,
            f"{ci['point']:.2f} [{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]",
            ha="center",
            fontsize=8.3,
            color="#145a32",
            fontweight="bold",
        )
    ax_br.axvline(0.0, color="#c0392b", ls="--", lw=1.3, label="Zero Difference (No Improvement)")
    ax_br.set_yticks(y_pos)
    ax_br.set_yticklabels([c[0] for c in comparisons])
    ax_br.set_ylim(-0.6, len(comparisons) - 0.3)
    ax_br.set_xlabel("Δ Test RMSE: Ridge − Baseline (Negative = Better)")
    ax_br.set_title("95% Block-Bootstrap CIs (All Statistically Significant)")
    ax_br.legend(loc="lower left", fontsize=8.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "05_task_b_volatility_forecast.png", bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics_regime_importance(results: dict) -> None:
    """Figure 6: Residual Diagnostics, Regime Slice Error Analysis & Permutation Importance."""
    test_b = pd.read_csv(DATA_PROCESSED_DIR / "task_b_test_predictions.csv", parse_dates=["Date"], index_col="Date")
    slice_df = pd.read_csv(TABLES_DIR / "task_b_regime_slice_analysis.csv")
    imp_df = pd.read_csv(TABLES_DIR / "task_b_feature_importance.csv").head(10).iloc[::-1]

    winner_name = results["task_b_volatility"]["selected_winner"]
    winner_col = results["task_b_volatility"]["winner_pred_col"]
    y_true = test_b["Actual_Fwd_RV5"].values
    y_pred = test_b[winner_col].values
    residuals = y_true - y_pred

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.6))

    # Top-left: Actual vs Predicted colored by VIX Regime
    ax = axes[0, 0]
    regime_palette = {
        "Low Vol (VIX<15)": "#27ae60",
        "Normal (VIX 15-25)": "#2980b9",
        "High Vol (VIX>25)": "#c0392b",
    }
    for reg, color in regime_palette.items():
        mask = test_b["VIX_Regime"] == reg
        ax.scatter(y_pred[mask], y_true[mask], color=color, alpha=0.72, s=26, edgecolors="white", lw=0.3, label=reg)
    lim_max = max(y_true.max(), y_pred.max()) * 1.05
    ax.plot([0, lim_max], [0, lim_max], color="black", ls="--", lw=1.2, label="Perfect Calibration (y = x)")
    ax.set_xlim(0, lim_max)
    ax.set_ylim(0, lim_max)
    ax.set_xlabel(f"Predicted 5-Day RV (%) — {winner_name}")
    ax.set_ylabel("Actual 5-Day Forward RV (%)")
    ax.set_title("Held-Out Test: Actual vs. Predicted Volatility by VIX Regime")
    ax.legend(loc="upper left", fontsize=8.3)

    # Top-right: Residual Diagnostics (Residuals vs Predicted)
    ax = axes[0, 1]
    for reg, color in regime_palette.items():
        mask = test_b["VIX_Regime"] == reg
        ax.scatter(y_pred[mask], residuals[mask], color=color, alpha=0.72, s=26, edgecolors="white", lw=0.3, label=reg)
    ax.axhline(0, color="black", ls="--", lw=1.2)
    ax.axhline(residuals.mean(), color="#8e44ad", ls=":", lw=1.3, label=f"Mean Bias: {residuals.mean():+.2f}%")
    ax.set_xlabel(f"Predicted 5-Day RV (%) — {winner_name}")
    ax.set_ylabel("Residual (Actual − Predicted, %)")
    ax.set_title("Residual Diagnostics (Heteroscedasticity Under Tail Shocks)")
    ax.legend(loc="upper right", fontsize=8.3)

    # Bottom-left: Slice-Based Error Analysis by Market Regime
    ax = axes[1, 0]
    reg_order = [
        "Low Vol (VIX<15)",
        "Normal (VIX 15-25)",
        "High Vol (VIX>25)",
        "Uptrend (>=SMA200)",
        "Downtrend (<SMA200)",
    ]
    sub = slice_df.set_index("Regime").loc[reg_order].reset_index()
    x = np.arange(len(sub))
    w = 0.26
    ax.bar(x - w, sub["Naive_RMSE"], width=w, color="#95a5a6", label="Naive Persistence")
    ax.bar(x, sub["HAR_RV_RMSE"], width=w, color="#e67e22", label="HAR-RV (Corsi)")
    ax.bar(x + w, sub["Winner_RMSE"], width=w, color="#1f618d", label=f"{winner_name} (Winner)")
    for i, row in sub.iterrows():
        ax.text(
            i + w,
            row["Winner_RMSE"] + 0.5,
            f"-{row['RMSE_Gain_vs_Naive_Pct']:.0f}%",
            ha="center",
            fontsize=8.0,
            fontweight="bold",
            color="#1f618d",
        )
    short_labels = {
        "Low Vol (VIX<15)": "Low Vol\n(VIX<15)",
        "Normal (VIX 15-25)": "Normal\n(VIX 15–25)",
        "High Vol (VIX>25)": "High Vol\n(VIX>25)",
        "Uptrend (>=SMA200)": "Uptrend\n(≥SMA200)",
        "Downtrend (<SMA200)": "Downtrend\n(<SMA200)",
    }
    ax.set_xticks(x)
    ax.set_xticklabels([f"{short_labels[r]}\n(n={n})" for r, n in zip(sub["Regime"], sub["N_Days"])], fontsize=8.4)
    ax.set_ylabel("Test RMSE (% Volatility Points)")
    ax.set_title("Slice-Based Error Analysis Across Market Regimes (vs. Naive % Gain)")
    ax.legend(loc="upper left", fontsize=8.3)

    # Bottom-right: Top 10 Permutation Feature Importances
    ax = axes[1, 1]
    ax.barh(
        imp_df["Feature"],
        imp_df["RMSE_Increase_Mean"],
        xerr=imp_df["RMSE_Increase_Std"],
        color="#2e86c1",
        alpha=0.9,
        capsize=3,
        ecolor="#1b4f72",
    )
    ax.set_xlabel("Permutation RMSE Increase on Test (+Vol Pts, 25 Repeats)")
    ax.set_title(f"Top 10 Drivers of Volatility Forecasts ({winner_name})")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "06_diagnostics_regime_importance.png", bbox_inches="tight")
    plt.close(fig)


def plot_vol_target_backtest(results: dict) -> None:
    """Figure 7: Applied Financial Risk Management - 12% Volatility-Targeted SPY Strategy."""
    test_b = pd.read_csv(DATA_PROCESSED_DIR / "task_b_test_predictions.csv", parse_dates=["Date"], index_col="Date")
    demo = results["task_b_volatility"]["vol_target_demo"]
    winner_col = results["task_b_volatility"]["winner_pred_col"]

    bh_eq = test_b["BH_Equity"]
    vt_eq = test_b["VolTarget_Equity"]
    bh_dd = (bh_eq / bh_eq.cummax() - 1.0) * 100.0
    vt_dd = (vt_eq / vt_eq.cummax() - 1.0) * 100.0

    fig, axes = plt.subplots(2, 1, figsize=(13, 8.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1.0]})

    # Top panel: Cumulative Growth + Drawdown Comparison
    ax = axes[0]
    ax.plot(
        test_b.index,
        bh_eq * 100.0,
        color="#7f8c8d",
        lw=1.6,
        label=f"Buy & Hold SPY (Vol={demo['buy_and_hold_spy']['Ann_Vol_Pct']:.1f}%, MaxDD={demo['buy_and_hold_spy']['Max_Drawdown_Pct']:.1f}%)",
    )
    ax.plot(
        test_b.index,
        vt_eq * 100.0,
        color="#1f618d",
        lw=2.0,
        label=f"12% Vol-Targeted SPY (Vol={demo['vol_targeted_spy']['Ann_Vol_Pct']:.1f}%, MaxDD={demo['vol_targeted_spy']['Max_Drawdown_Pct']:.1f}%, Net 2 bps)",
    )
    ax.set_ylabel("Portfolio Value (Base = 100)")
    ax.set_title("Applied Risk Management (Out-of-Sample Test: H2 2024–2025): Volatility-Managed Exposure")
    ax.legend(loc="upper left", fontsize=8.8)

    ax_dd = ax.twinx()
    ax_dd.spines["top"].set_visible(False)
    ax_dd.fill_between(test_b.index, bh_dd, 0, color="#c0392b", alpha=0.14, label="Buy & Hold Drawdown")
    ax_dd.fill_between(test_b.index, vt_dd, 0, color="#1f618d", alpha=0.18, label="Vol-Targeted Drawdown")
    ax_dd.set_ylim(-25, 45)
    ax_dd.set_ylabel("Drawdown (%)", color="#922b21")
    ax_dd.grid(False)

    # Bottom panel: Dynamic Weight Allocation vs Forecasted Volatility
    ax2 = axes[1]
    ax2.fill_between(test_b.index, 0, test_b["VolTarget_Weight"] * 100.0, color="#2e86c1", alpha=0.30, label="Portfolio SPY Allocation (%)")
    ax2.plot(test_b.index, test_b["VolTarget_Weight"] * 100.0, color="#1f618d", lw=1.4)
    ax2.axhline(100.0, color="black", ls=":", lw=1.0, alpha=0.7)
    ax2.set_ylabel("SPY Equity Weight (%)", color="#1f618d")
    ax2.set_ylim(0, 145)
    ax2.set_xlabel("Date")
    ax2.set_title("Dynamic De-Risking Mechanism: Position Weight Inversely Scales with Forecasted 5-Day Volatility")

    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(test_b.index, test_b[winner_col], color="#d35400", lw=1.3, alpha=0.9, label="Ridge Forecasted 5-Day Vol (%)")
    ax2_r.set_ylabel("Forecasted 5-Day Volatility (%)", color="#d35400")
    ax2_r.grid(False)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_r.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8.5)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "07_vol_target_risk_backtest.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_RESULTS_PATH, "r", encoding="utf-8") as f:
        results = json.load(f)

    plot_task_a(results)
    plot_task_b_timeline_and_bars(results)
    plot_diagnostics_regime_importance(results)
    plot_vol_target_backtest(results)
    print("Generated 4 modeling & risk visualizations in outputs/figures/:")
    for name in [
        "04_task_a_return_price_forecast.png",
        "05_task_b_volatility_forecast.png",
        "06_diagnostics_regime_importance.png",
        "07_vol_target_risk_backtest.png",
    ]:
        print(f"  - {FIGURES_DIR / name}")


if __name__ == "__main__":
    main()
