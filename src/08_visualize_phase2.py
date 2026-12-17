"""Step 8: Generate Publication-Quality Phase 2 Visualizations.

Produces 3 multi-panel charts covering:
  - 08_ablation_and_multi_asset_vol.png
  - 09_multi_asset_risk_parity_performance.png
  - 10_risk_parity_allocations_and_risk_frontier.png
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
from src.config import DATA_PROCESSED_DIR, FIGURES_DIR, PHASE2_RESULTS_PATH, TABLES_DIR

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


def plot_ablation_and_multi_asset(p2: dict) -> None:
    """Figure 8: SPY Ablation, Enriched Feature Importance & 5-ETF Volatility Forecasting."""
    abl = pd.DataFrame(p2["spy_ablation"]["ablation_table"])
    imp = pd.DataFrame(p2["spy_ablation"]["top_12_features"]).iloc[::-1]
    multi = pd.DataFrame(p2["multi_asset_vol"]["evaluation_table"])
    new_feats = set(p2["spy_ablation"]["new_stress_features"])

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0))

    # Top-left: SPY Ablation Study (RMSE & MAE)
    ax = axes[0, 0]
    short_names = [
        "Naive (RV_5d)",
        "HAR-RV",
        "Base Ridge\n(37 feats)",
        "Base Blend\n(Ridge+GB)",
        "Enriched Ridge\n(+10 stress)",
        "Enriched GB\n(+10 stress)",
        "Enriched Blend\n(Ridge+GB)",
    ]
    y = np.arange(len(abl))
    h = 0.36
    ax.barh(y + h / 2, abl["RMSE"], height=h, color="#1f618d", alpha=0.92, label="Test RMSE (vol pts)")
    ax.barh(y - h / 2, abl["MAE"], height=h, color="#e67e22", alpha=0.88, label="Test MAE (vol pts)")
    for i, row in abl.iterrows():
        ax.text(row["RMSE"] + 0.14, i + h / 2, f"{row['RMSE']:.2f}", va="center", fontsize=8.0, color="#1b4f72", fontweight="bold")
        ax.text(row["MAE"] + 0.14, i - h / 2, f"{row['MAE']:.2f}", va="center", fontsize=8.0, color="#a04000")
    ax.set_yticks(y)
    ax.set_yticklabels(short_names, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, abl["RMSE"].max() * 1.18)
    ax.set_xlabel("Held-Out Test Error (% Volatility Points, Lower = Better)")
    ax.set_title("SPY Ablation: Base vs. Enriched Stress Features & Ridge+GB Blend")
    ax.legend(loc="lower right", fontsize=8.3)

    # Top-right: Top 12 Enriched Feature Importances (highlight new Phase 2 features)
    ax = axes[0, 1]
    f_colors = ["#c0392b" if f in new_feats else "#2e86c1" for f in imp["Feature"]]
    ax.barh(
        imp["Feature"],
        imp["RMSE_Increase_Mean"],
        xerr=imp["RMSE_Increase_Std"],
        color=f_colors,
        alpha=0.9,
        capsize=3,
        ecolor="#2c3e50",
    )
    # Custom legend patches
    from matplotlib.patches import Patch
    ax.legend(
        handles=[
            Patch(facecolor="#c0392b", alpha=0.9, label="New Phase 2 VIX-Term / Credit Features"),
            Patch(facecolor="#2e86c1", alpha=0.9, label="Phase 1 Core Features"),
        ],
        loc="lower right",
        fontsize=8.2,
    )
    ax.set_xlabel("Permutation RMSE Increase on Test (+Vol Pts, 20 Repeats)")
    ax.set_title("Top 12 Drivers of Enriched SPY Volatility Blend")

    # Bottom-left: 5-ETF Volatility Forecast RMSE Comparison
    ax = axes[1, 0]
    x = np.arange(len(multi))
    w = 0.26
    ax.bar(x - w, multi["Naive_RMSE"], width=w, color="#95a5a6", label="Naive Persistence (RV_5d)")
    ax.bar(x, multi["HAR_RMSE"], width=w, color="#e67e22", label="HAR-RV (Corsi 2009)")
    ax.bar(x + w, multi["Blend_RMSE"], width=w, color="#1f618d", label="Ridge+GB Enriched Blend")
    for i, row in multi.iterrows():
        star = "*" if row["Significant_vs_Naive"] else ""
        ax.text(
            i + w,
            row["Blend_RMSE"] + 0.28,
            f"-{row['RMSE_Gain_vs_Naive_Pct']:.0f}%{star}",
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#1f618d",
        )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [
            "SPY\n(Large-Cap)",
            "QQQ\n(Nasdaq-100)",
            "IWM\n(Small-Cap)",
            "TLT\n(20Y Bonds)",
            "GLD\n(Gold)",
        ],
        fontsize=8.6,
    )
    ax.set_ylim(0, multi["Naive_RMSE"].max() * 1.18)
    ax.set_ylabel("Held-Out Test RMSE (% Volatility Points)")
    ax.set_title("5-Asset Volatility Forecast Error (* = 95% CI Significant vs. Naive)")
    ax.legend(loc="upper right", fontsize=8.2)

    # Bottom-right: Adaptive Validation-Tuned Blend Weights Across Asset Classes
    ax = axes[1, 1]
    y_a = np.arange(len(multi))
    w_r = multi["Blend_W_Ridge"].values * 100.0
    w_g = (1.0 - multi["Blend_W_Ridge"].values) * 100.0
    ax.barh(y_a, w_r, color="#1f618d", alpha=0.92, height=0.55, label="Ridge (Linear VIX/HAR Structure)")
    ax.barh(y_a, w_g, left=w_r, color="#d35400", alpha=0.88, height=0.55, label="Gradient Boosting (Non-Linear Regimes)")
    for i, (vr, vg) in enumerate(zip(w_r, w_g)):
        ax.text(vr / 2, i, f"{vr:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
        ax.text(vr + vg / 2, i, f"{vg:.0f}%", ha="center", va="center", color="white", fontweight="bold", fontsize=8.8)
    ax.set_yticks(y_a)
    ax.set_yticklabels(multi["Asset"], fontsize=9.5, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Validation-Tuned Ensemble Weight (%)")
    ax.set_title("Adaptive Ridge vs. Gradient Boosting Blend Weights by Asset Class")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.26), ncol=2, fontsize=8.3)

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "08_ablation_and_multi_asset_vol.png", bbox_inches="tight")
    plt.close(fig)


def plot_risk_parity_performance(p2: dict) -> None:
    """Figure 9: Out-of-Sample Multi-Asset Risk-Parity Equity Curves & Drawdowns."""
    eq = pd.read_csv(DATA_PROCESSED_DIR / "phase2_portfolio_equity_curves.csv", parse_dates=["Date"], index_col="Date")
    perf = {r["Strategy"]: r for r in p2["risk_parity_backtest"]["performance_table"]}

    styles = {
        "ML Forecast Risk Parity": {"color": "#1f618d", "lw": 2.3, "ls": "-"},
        "10% Vol-Targeted ML Risk Parity": {"color": "#1e8449", "lw": 2.1, "ls": "-"},
        "Trailing Risk Parity (1/RV22)": {"color": "#2e86c1", "lw": 1.3, "ls": "--"},
        "Equal-Weight (5 ETFs)": {"color": "#e67e22", "lw": 1.4, "ls": "-."},
        "Buy & Hold SPY": {"color": "#7f8c8d", "lw": 1.5, "ls": ":"},
        "Classic 60/40 (SPY/TLT)": {"color": "#8e44ad", "lw": 1.3, "ls": ":"},
    }

    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.8), sharex=True, gridspec_kw={"height_ratios": [1.45, 1.0]})

    # Top panel: Cumulative Equity Growth (Base = 100)
    ax = axes[0]
    for name, st in styles.items():
        r = perf[name]
        lbl = f"{name} (Ret={r['Total_Return_Pct']:+.1f}%, Vol={r['Ann_Vol_Pct']:.1f}%, Sharpe={r['Sharpe_Ratio']:.2f})"
        ax.plot(eq.index, eq[name], label=lbl, **st)
    ax.axhline(100.0, color="black", lw=0.7, alpha=0.4)
    ax.set_ylabel("Portfolio Value (Base = 100)")
    ax.set_title("Multi-Asset Portfolio Performance on Held-Out Test (H2 2024 – 2025, Net of 2 bps Turnover Cost)")
    ax.legend(loc="upper left", fontsize=8.3)

    # Bottom panel: Underwater Drawdown Curves (key 4 strategies for visual clarity)
    ax2 = axes[1]
    dd_strats = [
        ("Buy & Hold SPY", "#c0392b", 1.4, ":"),
        ("Classic 60/40 (SPY/TLT)", "#8e44ad", 1.2, "-."),
        ("ML Forecast Risk Parity", "#1f618d", 1.9, "-"),
        ("10% Vol-Targeted ML Risk Parity", "#1e8449", 2.0, "-"),
    ]
    for name, col, lw, ls in dd_strats:
        dd = (eq[name] / eq[name].cummax() - 1.0) * 100.0
        max_dd = perf[name]["Max_Drawdown_Pct"]
        ax2.plot(eq.index, dd, color=col, lw=lw, ls=ls, label=f"{name} (MaxDD={max_dd:.1f}%)")
        if name == "Buy & Hold SPY":
            ax2.fill_between(eq.index, dd, 0, color=col, alpha=0.10)
        elif name == "10% Vol-Targeted ML Risk Parity":
            ax2.fill_between(eq.index, dd, 0, color=col, alpha=0.14)

    ax2.set_ylabel("Drawdown from Peak (%)")
    ax2.set_xlabel("Date")
    ax2.set_title("Underwater Drawdown Comparison (April 2025 Tariff Shock Cut by More Than Half)")
    ax2.legend(loc="lower right", fontsize=8.4)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "09_multi_asset_risk_parity_performance.png", bbox_inches="tight")
    plt.close(fig)


def plot_allocations_and_frontier(p2: dict) -> None:
    """Figure 10: Dynamic ML Risk-Parity Allocations & Risk-Return Efficient Frontier."""
    weights = pd.read_csv(DATA_PROCESSED_DIR / "phase2_ml_rp_weights.csv", parse_dates=["Date"], index_col="Date") * 100.0
    bt = pd.DataFrame(p2["risk_parity_backtest"]["performance_table"])

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Left: Stacked area of dynamic ML Risk-Parity allocations
    ax = axes[0]
    asset_order = ["SPY", "QQQ", "IWM", "TLT", "GLD"]
    asset_colors = ["#1f618d", "#2e86c1", "#5dade2", "#27ae60", "#f1c40f"]
    asset_labels = [
        f"SPY (avg {weights['SPY'].mean():.1f}%)",
        f"QQQ (avg {weights['QQQ'].mean():.1f}%)",
        f"IWM (avg {weights['IWM'].mean():.1f}%)",
        f"TLT (avg {weights['TLT'].mean():.1f}%)",
        f"GLD (avg {weights['GLD'].mean():.1f}%)",
    ]
    ax.stackplot(
        weights.index,
        [weights[c].values for c in asset_order],
        labels=asset_labels,
        colors=asset_colors,
        alpha=0.88,
    )
    ax.set_ylim(0, 100)
    ax.set_ylabel("Portfolio Allocation Weight (%)")
    ax.set_xlabel("Date")
    ax.set_title("Dynamic ML Forecast Risk-Parity Weights (Automatic Shift to Bonds/Gold in Stress)")
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.tick_params(axis="x", rotation=18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=8.3)

    # Right: Risk-Return Efficient Frontier Scatter
    ax2 = axes[1]
    vol_grid = np.linspace(8.5, 20.5, 100)
    iso_specs = [
        (1.0, ":", 19.8, 19.9),
        (1.5, "--", 17.6, 26.5),
        (2.0, "-.", 13.1, 26.4),
    ]
    for sr, ls, lx, ly in iso_specs:
        ax2.plot(vol_grid, sr * vol_grid, color="#bdc3c7", ls=ls, lw=1.0, zorder=1)
        ax2.text(lx, ly, f"Sharpe={sr:.1f}", fontsize=7.8, color="#7f8c8d", ha="center", va="bottom")

    palette = {
        "Buy & Hold SPY": "#616a6b",
        "Classic 60/40 (SPY/TLT)": "#8e44ad",
        "Equal-Weight (5 ETFs)": "#d35400",
        "Trailing Risk Parity (1/RV22)": "#2e86c1",
        "ML Forecast Risk Parity": "#1f618d",
        "10% Vol-Targeted ML Risk Parity": "#1e8449",
    }
    label_positions = {
        "ML Forecast Risk Parity": (9.7, 25.3),
        "Equal-Weight (5 ETFs)": (14.4, 24.1),
        "Trailing Risk Parity (1/RV22)": (13.3, 20.7),
        "10% Vol-Targeted ML Risk Parity": (9.5, 16.5),
        "Buy & Hold SPY": (16.1, 16.0),
        "Classic 60/40 (SPY/TLT)": (13.2, 12.1),
    }

    for _, row in bt.iterrows():
        name = row["Strategy"]
        size = 90 + row["Calmar_Ratio"] * 65
        ax2.scatter(
            row["Ann_Vol_Pct"],
            row["Ann_Return_Pct"],
            s=size,
            color=palette[name],
            edgecolors="black",
            lw=0.9,
            zorder=5,
        )
        tx, ty = label_positions[name]
        short = name.replace(" (5 ETFs)", "").replace(" (SPY/TLT)", "").replace(" (1/RV22)", "")
        ax2.annotate(
            f"{short}\n(SR={row['Sharpe_Ratio']:.2f}, Calmar={row['Calmar_Ratio']:.2f})",
            xy=(row["Ann_Vol_Pct"], row["Ann_Return_Pct"]),
            xytext=(tx, ty),
            arrowprops={"arrowstyle": "->", "color": palette[name], "lw": 0.9, "alpha": 0.8},
            fontsize=7.9,
            fontweight="bold" if "ML" in name else "normal",
            color=palette[name],
        )

    ax2.set_xlim(9.2, 20.4)
    ax2.set_ylim(10.5, 27.8)
    ax2.set_xlabel("Realized Annualized Volatility (%)")
    ax2.set_ylabel("Annualized Net Return (%)")
    ax2.set_title("Held-Out Test Risk-Return Frontier (Bubble Size = Calmar Ratio)")

    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "10_risk_parity_allocations_and_risk_frontier.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(PHASE2_RESULTS_PATH, "r", encoding="utf-8") as f:
        p2 = json.load(f)

    plot_ablation_and_multi_asset(p2)
    plot_risk_parity_performance(p2)
    plot_allocations_and_frontier(p2)
    print("Generated 3 Phase 2 visualizations in outputs/figures/:")
    for name in [
        "08_ablation_and_multi_asset_vol.png",
        "09_multi_asset_risk_parity_performance.png",
        "10_risk_parity_allocations_and_risk_frontier.png",
    ]:
        print(f"  - {FIGURES_DIR / name}")


if __name__ == "__main__":
    main()
