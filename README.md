# VolParity — Multi-Asset Volatility Forecasting & ML Risk-Parity Engine

An end-to-end, reproducible quantitative finance data science pipeline built on **10 years of real-world U.S. financial market data (2016–2025, 2,514 trading days)** sourced from Yahoo Finance across **5 portfolio ETFs** (`SPY`, `QQQ`, `IWM`, `TLT`, `GLD`) and **5 market-stress/macro indicators** (`^VIX`, `^VIX3M`, `^TNX`, `HYG`, `LQD`).

## Project Scope (Phase 1 + Phase 2)

1. **Phase 1 — Single-Asset `SPY` Return vs. Volatility Study**:
   * **Task A (Next-Day Return & Close Price Forecasting)**: Tests `Naive Random Walk`, `Historical Drift`, `ARIMA(1,0,1)`, `Ridge`, `Random Forest`, and `Gradient Boosting` on strictly chronological splits (`Train: 2016–2022`, `Validation: 2023–H1 2024`, `Test: H2 2024–2025`).
   * **Task B (5-Day Forward Realized Volatility Forecasting)**: Benchmarks ML models against `Naive Persistence`, `VIX Implied Vol`, `RiskMetrics EWMA (0.94)`, and `HAR-RV (Corsi 2009)`, with 1,000 moving-block bootstrap 95% CIs, market-regime slice error analysis, and a 12% Volatility-Targeted SPY overlay.
2. **Phase 2 — Enriched Stress-Feature Ablation, Ridge+GB Blending & 5-ETF Risk Parity**:
   * **Ablation & Ensembling**: Evaluates adding **VIX Term Structure (`^VIX / ^VIX3M`)** and **Credit Spread (`HYG − LQD`)** stress features plus validation-tuned **Ridge + Gradient Boosting blending**.
   * **Multi-Asset Volatility & Risk-Parity Portfolio**: Trains per-asset Ridge+GB volatility forecasters across `SPY`, `QQQ`, `IWM`, `TLT`, and `GLD` and backtests 6 out-of-sample portfolio strategies net of `2 bps` daily turnover costs.

## Headline Out-of-Sample Results (`H2 2024 – 2025` Held-Out Test)

* **Weak-Form Market Efficiency Confirmed (Task A)**: No model beat the Naive Random Walk on next-day `SPY` returns (`ΔRMSE = -0.0119%`, 95% CI `[-0.0392%, +0.0125%]`).
* **Ridge+GB Volatility Blending Dominates (Task B + Phase 2A)**:
  * **Parsimonious 37-feature `Base Blend (Ridge+GB)`** achieved the best overall `SPY` Test **RMSE (`8.22`)**, **$R^2$ (`+0.436`)**, and **QLIKE (`0.458`)** — beating Naive Persistence by **`-26.2%` RMSE** and HAR-RV by **`-15.9%` RMSE**.
  * Adding `+10` **VIX-Term & Credit Spread** features sharpened typical-day **MAE (`5.03 -> 4.86`)** and **MAPE (`38.7% -> 36.2%`)**, with `VIX_Term_Ratio` (#2) and `VIX_Term_Spread` (#4) emerging as top drivers.
* **Cross-Asset Generalization (Phase 2B)**: Beat Naive Persistence across **all 5 ETFs** (`SPY -25.7%`, `QQQ -25.3%`, `IWM -19.8%`, `TLT -18.9%`, `GLD -13.2%`; statistically significant on 4 of 5) and beat HAR-RV on 4 of 5 ETFs.
* **Multi-Asset ML Forecast Risk Parity (Phase 2C, Net 2 bps)**:
  * **ML Forecast Risk Parity**: **`+34.81%` Total Return**, **`11.75%` Ann. Vol** (`-6.20%` lower than SPY, statistically significant), **`1.90` Sharpe** (vs. `1.04` SPY, `1.05` Classic 60/40, `1.72` Equal-Weight, `1.81` Trailing Risk Parity), and **`-10.55%` Max Drawdown** (vs. `-18.76%` SPY).
  * **10% Vol-Targeted ML Risk Parity**: **`+30.75%` Total Return**, **`11.07%` Ann. Vol**, **`-8.92%` Max Drawdown** (`-52.5%` drawdown reduction vs. SPY), and **`2.23` Calmar Ratio**.

## Project Structure

```text
Task_4/
├── README.md                                  # Project overview & quickstart
├── REPORT.md                                  # Full Phase 1 + Phase 2 report (10 embedded charts)
├── requirements.txt                           # Pinned virtual environment dependencies
├── run_pipeline.py                            # Single CLI entry point (runs full pipeline end-to-end)
├── data/
│   ├── raw/
│   │   ├── market_data.csv                    # Phase 1 core SPY + macro dataset (2,514 x 9)
│   │   └── multi_asset_data.csv               # Phase 2 10-ticker multi-asset dataset (2,514 x 30)
│   └── processed/                             # Engineered features, predictions & JSON summaries
├── src/
│   ├── config.py                              # Central paths, tickers, split dates & constants
│   ├── 01_fetch_data.py                       # Downloads 10 real-world Yahoo Finance tickers
│   ├── 02_eda_diagnostics.py                  # Data audit, ADF/KPSS, Ljung-Box, anomalies & EDA plots
│   ├── 03_feature_engineering.py              # 37 leak-free volatility, technical & macro features
│   ├── 04_train_evaluate.py                   # Phase 1 chronological CV, baselines, ML, CIs & slices
│   ├── 05_visualize_results.py                # Phase 1 evaluation, residual, regime & backtest charts
│   ├── 07_multi_asset_blend_risk_parity.py    # Phase 2 ablation, 5-ETF blending & Risk-Parity backtest
│   ├── 08_visualize_phase2.py                 # Phase 2 ablation, 5-ETF & Risk-Parity charts
│   └── 06_generate_report.py                  # Compiles REPORT.md strictly from verified JSONs
└── outputs/
    ├── figures/                               # 10 high-resolution PNG visualizations
    └── tables/                                # CSV tables for all statistical & model evaluations
```

## How to Reproduce

```powershell
# 1. Create virtual environment and install dependencies (if setting up fresh)
python -m venv .venv
.venv\Scripts\pip.exe install -r requirements.txt

# 2. Run the complete offline Phase 1 + Phase 2 pipeline
.venv\Scripts\python.exe run_pipeline.py

# Optional: Re-download fresh data from Yahoo Finance before running
.venv\Scripts\python.exe run_pipeline.py --fetch
```

Open **[REPORT.md](REPORT.md)** for the complete visual analysis, statistical tables, and production recommendations.
