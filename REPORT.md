# VolParity: Multi-Asset Volatility Forecasting & ML Risk-Parity Engine

> **Real-World Finance Data Science Report** — End-to-End S&P 500 (`SPY`) Return vs. Volatility Study & 5-ETF Cross-Asset Risk-Parity Portfolio (`2016–2025`)

## 1. Executive Summary

This project applies an end-to-end, leak-free data science workflow to **10 years of real-world U.S. financial market data** (2016-01-04 to 2025-12-31, **2,514 trading days**) sourced from Yahoo Finance, combining the **SPDR S&P 500 ETF (`SPY`)** with four cross-market risk and macro indicators (`^VIX`, `^TNX`, `QQQ`, and `GLD`).

Rather than naively fitting a single black-box regressor to raw stock prices (a classic trap where non-stationary $I(1)$ prices produce illusory $R^2 > 0.99$ without beating a random walk), this study decomposes market prediction into two rigorous, business-aligned tasks evaluated on identical strictly chronological splits:

1. **Task A — Next-Day (`t+1`) Return & Close Price Forecasting**: Tests whether statistical (`ARIMA`) and regularized ML models (`Ridge`, `Random Forest`, `Gradient Boosting`) can beat the **Naive Random Walk** and **Historical Drift** benchmarks.
2. **Task B — Forward 5-Day (`t+1..t+5`) Realized Volatility Forecasting (Risk Modeling)**: Evaluates whether cross-market, intraday range, and leverage-effect features outperform **Naive Persistence**, **VIX Implied Volatility**, **RiskMetrics EWMA**, and the academic gold-standard **HAR-RV (Corsi 2009)** model.

### Headline Findings

* **Returns Follow Weak-Form Market Efficiency**: On the held-out Test set (`H2 2024 – 2025`), the best ML model (`Gradient Boosting`, Return RMSE `1.1127%`) improved over the **Naive Random Walk** (`1.1245%`) by only **`-0.0119%`** (95% moving-block bootstrap CI: **`[-0.0392%, +0.0125%]`** — not statistically significant).
* **Risk (Volatility) Is Strongly and Significantly Forecastable**: Selected strictly on Validation RMSE, **L2-Regularized Ridge Regression (`alpha=1000`)** outperformed every benchmark on the held-out Test set (**RMSE = `8.27` vol pts, $R^2$ = `+0.429`, QLIKE = `0.488`**):
  * **`-25.8%` Test RMSE** and **`-55.8%` QLIKE loss** vs. Naive Persistence (`ΔRMSE = -2.87`, 95% CI `[-5.84, -0.95]`).
  * **`-15.4%` Test RMSE** vs. Corsi's **HAR-RV** econometric benchmark (`ΔRMSE = -1.50`, 95% CI `[-2.55, -0.55]`), more than doubling $R^2$ (`0.202` -> `0.429`).
* **Largest Gains Occur During Market Stress**: Slice-based error analysis shows Ridge reduced volatility forecast RMSE by **`39.5%`** vs. Naive during high-stress regimes (`VIX > 25`, including the April 2025 tariff selloff where 5-day realized volatility spiked to `91.0%`).
* **Actionable Portfolio Impact (Single-Asset & Multi-Asset Risk Parity)**:
  * On single-asset `SPY`, a **12% Volatility-Targeted overlay** cut maximum drawdown by **`31.1%`** (`-18.76%` -> `-12.93%`).
  * Extending our **Ridge+GB Blended Volatility Forecaster** across a **5-ETF cross-asset universe (`SPY`, `QQQ`, `IWM`, `TLT`, `GLD`)** powered an out-of-sample **ML Forecast Risk-Parity Portfolio** that achieved the highest **Sharpe Ratio (`1.90` vs. `1.04` SPY and `1.05` Classic 60/40)**, **`+34.81%`** net return, **`-6.20%` lower annualized volatility** (95% CI `[-9.48%, -3.22%]`), and **`-43.8%` shallower max drawdown** (`-10.55%`). Adding a **10% Volatility Target** slashed max drawdown by **`52.5%`** (`-8.92%`, Calmar **`2.23`**).

---

## 2. Dataset Schema, Audit & Exploratory Data Analysis

### 2.1 Data Source & Quality Audit

* **Source**: Real-world daily OHLCV market data downloaded via `yfinance` (`data/raw/market_data.csv`), covering **2016-01-04** to **2025-12-31** (`2,514` trading days, `9` raw columns).
* **Schema Integrity**: `0` duplicate dates and `0` invalid OHLC rows (`High < Low`, non-positive prices, or zero volume).
* **Missing Value Handling**: Exactly **1 missing value** was found in `TNX_Close` on **`2016-11-11` (Veterans Day)**, when U.S. Treasury bond markets were closed while U.S. equity exchanges remained open. Rather than dropping an otherwise valid SPY trading day (which would break return spacing), we created an explicit missingness indicator (`TNX_Was_Missing`) and applied a **causal forward-fill** (`ffill()`), using strictly the prior day's (`t-1`) yield with zero lookahead.

### 2.2 Long-Run Market Behavior & Anomaly Detection

Over the 10-year window, dividend-adjusted `SPY` climbed from **$169.05** to **$676.64** (**+300.25%** cumulative return, **14.89% CAGR**, **18.05%** annualized volatility, Sharpe ratio of **0.68** over the average 10-year Treasury yield of `2.69%`).

![SPY Price, Log Returns & Drawdown](outputs/figures/01_price_returns_drawdown.png)

* **Tail Risk & Non-Normality**: Daily log returns exhibit severe leptokurtosis (**excess kurtosis = `15.12`** vs. `0` for Gaussian) and negative crash skewness (**`-0.604`**; Jarque-Bera = `24,095.6`, p < 10^-300).
* **Extreme Return Anomalies (`|z| > 3.5`)**: We identified **`26`** extreme daily shocks across 10 years, heavily clustered in March 2020 (COVID-19 pandemic) and April 2025 (U.S. tariff shock/rebound):

| Date | SPY Close | Daily Return | Z-Score | VIX Close |
| :--- | ---: | ---: | ---: | ---: |
| 2020-03-16 | $218.09 | -10.94% | -10.24 | 82.69 |
| 2020-03-12 | $225.60 | -9.57% | -8.89 | 75.47 |
| 2025-04-09 | $539.67 | +10.50% | +8.74 | 33.62 |
| 2020-03-24 | $222.39 | +9.06% | +7.58 | 61.67 |
| 2020-03-09 | $249.35 | -7.81% | -7.20 | 54.46 |

### 2.3 Stationarity, Autocorrelation & Cross-Market Structure

Formal **Augmented Dickey-Fuller (ADF)** and **KPSS** tests confirm that raw stock prices are non-stationary $I(1)$, while daily log returns and 5-day realized volatility are stationary $I(0)$ — directly dictating our modeling choice to predict stationary returns ($d=1$ differenced log prices) and realized volatility rather than raw price levels.

| Series | ADF Stat | ADF p-value | KPSS Stat | KPSS p-value | Verdict |
| :--- | ---: | ---: | ---: | ---: | :--- |
| SPY_Close (Raw Price) | 0.758 | 0.9909 | 7.504 | 0.0100 | Non-stationary I(1) |
| SPY_LogRet (Daily Log Return) | -16.195 | 4.13e-29 | 0.028 | 0.1000 | Stationary I(0) |
| RV_5d (5-Day Realized Volatility %) | -5.917 | 2.56e-07 | 0.426 | 0.0659 | Stationary I(0) |
| VIX_Close (Implied Volatility) | -5.327 | 4.83e-06 | 0.961 | 0.0100 | Trend/Borderline stationary |

Furthermore, the **Ljung-Box test at lag 10** reveals the fundamental asymmetry of financial time series: squared log returns exhibit massive autocorrelation (**Q(10) = `2,606.05`**, p ≈ 0) — more than **12× stronger** than raw returns (`216.38`), confirming strong **ARCH volatility clustering** visible in the ACF panels below.

![Return Distribution, Q-Q Plot & ACF Diagnostics](outputs/figures/02_distribution_and_acf.png)

Cross-market daily return correlations confirm strong equity-fear asymmetry (**`SPY` vs. `ΔVIX` = `-0.791`**), tight growth-equity co-movement (**`SPY` vs. `QQQ` = `0.933`**), and safe-haven diversification (**`SPY` vs. `GLD` = `0.051`**). Seasonally, **Nov** delivered the strongest annualized mean return (`+51.24%`), **Sep** was the weakest (`-16.12%`, consistent with the historical "September Effect"), and **Mar** registered the highest annualized volatility (`32.18%`).

![Cross-Market Correlations & Monthly Seasonality](outputs/figures/03_cross_market_and_seasonality.png)

---

## 3. Feature Engineering & Strictly Chronological Validation Design

To guarantee **zero lookahead bias**, every feature at row `t` is computed solely from observations at or before market close on day `t`, while targets strictly measure future outcomes (`t+1` or `[t+1..t+5]`). After trimming `204` initial 200-day SMA warm-up and tail target rows, **2,310 trading days** with **37 engineered features** (`36` numeric + `1` nominal categorical `DayOfWeek`) enter modeling:

* **Multi-Horizon Realized & Intraday Volatility**: `RV_1d`, `RV_5d`, `RV_22d`, `RV_66d`, Parkinson intraday high-low volatility (`Parkinson_Vol_1d/5d`), `Intraday_Range_Pct`, `Overnight_Gap_Pct`, and `RV_Ratio_5_22`.
* **Asymmetric Leverage Effect**: `Neg_Ret_1d` and `Downside_Vol_5d` (capturing the empirical asymmetry where market selloffs elevate future volatility far more than rallies).
* **Momentum, Mean Reversion & Liquidity**: Lagged daily returns (`Ret_Lag0/1/2/5`), `Mom_5d/21d/63d`, distance from `SMA20/50/200`, 14-day `RSI_14`, normalized `MACD_Hist_Pct`, and `Vol_Ratio_20d`.
* **Cross-Market Macro & Risk Premium Signals**: `VIX_Close`, `VIX_Change_1d/5d`, Variance Risk Premium proxy (`VIX_RV22_Spread`), `TNX_Close`, `TNX_Change_5d/21d`, `QQQ_SPY_Spread_5d`, `GLD_Ret_5d`, cyclical month (`Month_Sin/Cos`), `DayOfWeek` (one-hot encoded inside `ColumnTransformer`), and `TNX_Was_Missing`.

### Strict Chronological Splits & Featurization Ordering

All scalers (`StandardScaler`) and encoders (`OneHotEncoder`) are wrapped inside `scikit-learn` `Pipeline` objects fitted **strictly on `Train`** during validation (with 5-fold `TimeSeriesSplit` inside `Train` for hyperparameter tuning), and refitted on **`Train + Validation`** before a single final evaluation on the held-out **`Test`** set:

| Split | Date Window | Trading Days | Share |
| :--- | :--- | ---: | ---: |
| Train | 2016-10-17 to 2022-12-30 | 1,563 | 67.7% |
| Validation | 2023-01-03 to 2024-06-28 | 374 | 16.2% |
| Test | 2024-07-01 to 2025-12-23 | 373 | 16.1% |

---

## 4. Task A: Next-Day (`t+1`) Return & Price Forecasting Results

### Validation Performance (`2023-01-03` to `2024-06-28`)

| Model | Train Ret RMSE | Val Ret RMSE | Val Ret MAE | Val R² | Dir. Acc. | Val Price RMSE | Fit Time |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Historical Drift | 1.2385% | 0.7764% | 0.6004% | -0.0055 | 56.68% | $3.31 | 0.000s |
| Gradient Boosting | 1.1655% | 0.7772% | 0.6031% | -0.0076 | 53.74% | $3.31 | 4.609s |
| Ridge Regression | 1.2206% | 0.7781% | 0.6052% | -0.0099 | 50.80% | $3.32 | 8.177s |
| Naive Random Walk | 1.2393% | 0.7809% | 0.6055% | -0.0173 | 56.68% | $3.33 | 0.000s |
| Random Forest | 1.1994% | 0.7822% | 0.6098% | -0.0206 | 48.40% | $3.33 | 2.440s |
| ARIMA(1,0,1) | 1.2743% | 0.7925% | 0.6223% | -0.0477 | 50.00% | $3.38 | 0.195s |

### Held-Out Test Performance (`2024-07-01` to `2025-12-23`)

| Model | Test Ret RMSE | Test Ret MAE | Test R² | Dir. Acc. | Test Price RMSE | Test Price MAPE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gradient Boosting | 1.1127% | 0.7100% | +0.0174 | 57.64% | $6.18 | 0.7101% |
| ARIMA(1,0,1) | 1.1135% | 0.7107% | +0.0160 | 55.76% | $6.18 | 0.7110% |
| Historical Drift | 1.1226% | 0.7123% | -0.0001 | 58.71% | $6.22 | 0.7124% |
| Ridge Regression | 1.1232% | 0.7102% | -0.0014 | 55.50% | $6.22 | 0.7104% |
| Naive Random Walk | 1.1245% | 0.7198% | -0.0037 | 58.71% | $6.23 | 0.7195% |

![Task A Return & Reconstructed Close Forecast](outputs/figures/04_task_a_return_price_forecast.png)

### Key Analytical Takeaways (Task A)

1. **The Raw-Price Forecasting Trap**: Looking purely at the left panel above, reconstructed next-day prices track actual `SPY` closes within `~0.71% MAPE` (`~$6.18` RMSE on a `$500–$680` ETF). However, a **zero-intelligence Naive Random Walk (`P_hat[t+1] = P[t]`)** achieves virtually identical price accuracy (`$6.23` RMSE, `0.72%` MAPE).
2. **No Statistically Significant Edge Over Random Walk**: On Validation, simple **Historical Drift** (`0.7764%` RMSE) beat every ML and ARIMA model, and all models posted negative out-of-sample $R^2$. On Test, the best ML model (`Gradient Boosting`, `1.1127%`) edged out Naive Random Walk (`1.1245%`) by just `-0.0119%`, with a 95% moving-block bootstrap CI of **`[-0.0392%, +0.0125%]`** spanning zero.
3. **Regularization Prevented Severe Overfitting**: Notice that `TimeSeriesSplit` automatically selected strong regularization (`Ridge alpha=10,000`, shallow `max_depth=2–3` trees), shrinking noisy return predictions toward the unconditional drift rather than memorizing training noise (`Train RMSE` stayed close to `Val RMSE`).

---

## 5. Task B: Forward 5-Day Realized Volatility Forecasting Results

### Validation Performance (`2023-01-03` to `2024-06-28`)

| Model | Train RMSE | Val RMSE | Val MAE | Val MAPE | Val R² | Val QLIKE | Fit / Inference |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ridge Regression | 7.93 | 3.75 | 2.97 | 30.2% | +0.170 | 0.261 | 0.225s / 6.20ms |
| RiskMetrics EWMA (0.94) | 10.02 | 4.06 | 3.18 | 38.1% | +0.027 | 0.231 | 0.002s / 0.05ms |
| Gradient Boosting | 6.47 | 4.20 | 3.21 | 35.6% | -0.040 | 0.235 | 7.278s / 4.41ms |
| HAR-RV (Corsi 2009) | 8.70 | 4.32 | 3.37 | 39.0% | -0.100 | 0.275 | 0.003s / 1.52ms |
| Naive Persistence (RV_5d) | 9.46 | 4.90 | 3.86 | 41.5% | -0.413 | 0.582 | 0.000s / 0.01ms |
| VIX Implied Baseline | 9.72 | 5.47 | 4.61 | 55.3% | -0.763 | 0.312 | 0.000s / 0.01ms |
| Random Forest | 5.31 | 5.65 | 4.58 | 48.6% | -0.879 | 0.313 | 4.470s / 75.78ms |

*Overfitting Check*: Notice how **Random Forest** achieved the lowest training error (`Train RMSE = 5.31`) yet suffered the **worst** validation error (`Val RMSE = 5.65`, $R^2 = -0.879$), demonstrating classic tree overfitting to 2020 COVID crisis spikes. Conversely, L2-regularized **Ridge Regression (`alpha=1000`)** generalized best on Validation (`RMSE = 3.75`, $R^2 = +0.170$) with sub-second training (`0.23s`) and `6.2 ms` batch inference, making it our selected production candidate.

### Held-Out Test Performance (`2024-07-01` to `2025-12-23`, Retrained on Train + Validation)

| Model | Test RMSE | Test MAE | Test MAPE | Test R² | Test QLIKE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Ridge Regression** | 8.27 | 4.97 | 37.6% | +0.429 | 0.488 |
| Gradient Boosting | 8.39 | 4.92 | 39.0% | +0.412 | 0.465 |
| Random Forest | 9.20 | 5.17 | 40.1% | +0.293 | 0.476 |
| HAR-RV (Corsi 2009) | 9.78 | 5.83 | 45.3% | +0.202 | 0.626 |
| VIX Implied Baseline | 9.88 | 7.39 | 75.3% | +0.186 | 0.551 |
| Naive Persistence (RV_5d) | 11.14 | 6.55 | 48.2% | -0.036 | 1.106 |
| RiskMetrics EWMA (0.94) | 11.29 | 7.18 | 59.6% | -0.064 | 0.695 |

![Task B Volatility Forecast Timeline & Bootstrap CIs](outputs/figures/05_task_b_volatility_forecast.png)

### Statistical Significance (1,000 Moving-Block Bootstrap Resamples, Block Length = 5 Days)

Because 5-day forward volatility targets overlap across consecutive trading days, we used **moving-block bootstrapping** (block size = 5 days) rather than i.i.d. resampling to preserve serial correlation in forecast errors:

* **Ridge vs. Naive Persistence (`RV_5d`)**: Test ΔRMSE = **`-2.87`** vol pts, 95% CI **`[-5.84, -0.95]`** (statistically significant; `-25.8%` error reduction, `-55.8%` QLIKE reduction).
* **Ridge vs. HAR-RV (Corsi 2009)**: Test ΔRMSE = **`-1.50`** vol pts, 95% CI **`[-2.55, -0.55]`** (statistically significant; `-15.4%` error reduction).
* **Ridge vs. VIX Implied Baseline**: Test ΔRMSE = **`-1.61`** vol pts, 95% CI **`[-2.57, -0.91]`** (statistically significant — correcting VIX's systematic positive Variance Risk Premium bias!).
* **Runner-Up Trade-Off**: **Gradient Boosting** was a very strong runner-up (`Test RMSE = 8.39`, $R^2 = +0.412$) and slightly edged Ridge on MAE (`4.92` vs. `4.97`) and QLIKE (`0.465` vs. `0.488`), confirming non-linear interactions add value under extreme tails, though Ridge remains superior on primary RMSE, stability across calm and stressed eras, interpretability, and training speed (`32×` faster to fit).

---

## 6. Residual Diagnostics, Regime Slice Analysis & Feature Interpretability

![Residual Diagnostics, Regime Slices & Feature Importance](outputs/figures/06_diagnostics_regime_importance.png)

### 6.1 Slice-Based Error Analysis Across Market Regimes (Held-Out Test)

| Market Regime (Day t) | Days | Mean Actual RV5 | Naive RMSE | HAR-RV RMSE | Ridge Regression RMSE | Mean Bias | RMSE Gain vs. Naive |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| High Vol (VIX>25) | 24 | 31.53% | 29.60 | 23.80 | **17.92** | +2.23 | **-39.5%** |
| Low Vol (VIX<15) | 57 | 10.94% | 6.29 | 5.48 | **5.51** | -2.27 | **-12.4%** |
| Normal (VIX 15-25) | 292 | 13.27% | 8.88 | 8.35 | **7.42** | -0.37 | **-16.4%** |
| Downtrend (<SMA200) | 42 | 30.86% | 27.80 | 24.41 | **20.11** | -4.17 | **-27.7%** |
| Uptrend (>=SMA200) | 331 | 11.96% | 6.47 | 5.66 | **5.08** | -0.03 | **-21.5%** |

* **Crisis Resilience**: In **High Vol (`VIX > 25`)** periods (`n=24` days, mean actual 5-day volatility `31.53%`), Ridge cut RMSE from **`29.60`** (Naive) and **`23.80`** (HAR-RV) down to **`17.92`** — a **`39.5%` reduction** when portfolio risk decisions matter most.
* **Calibration & Failure Modes**: Overall test bias is minimal (`+0.50%` mean residual; `-0.03%` in Uptrends and `-0.37%` in Normal VIX regimes). The residual plot reveals expected **heteroscedasticity** during sudden exogenous shocks (e.g., the April 2025 tariff announcement spike to `91.0%` 5-day RV), where no strictly backward-looking model can anticipate an unscheduled policy announcement before it occurs.

### 6.2 Feature Importance (Permutation Importance on Held-Out Test, 25 Repeats)

| Rank | Feature | Mean Test RMSE Increase (Vol Pts) | Std (25 Repeats) |
| ---: | :--- | ---: | ---: |
| 1 | VIX_Change_5d | +0.1512 | ±0.0302 |
| 2 | VIX_Close | +0.1248 | ±0.0521 |
| 3 | Ret_Lag1 | +0.0844 | ±0.0210 |
| 4 | Dist_SMA50_Pct | +0.0662 | ±0.0199 |
| 5 | Dist_SMA20_Pct | +0.0561 | ±0.0208 |
| 6 | Overnight_Gap_Pct | +0.0526 | ±0.0190 |
| 7 | Month_Sin | +0.0503 | ±0.0180 |
| 8 | Downside_Vol_5d | +0.0502 | ±0.0270 |
| 9 | Mom_21d | +0.0388 | ±0.0173 |
| 10 | RV_5d | +0.0381 | ±0.0461 |

**Economic Intuition**: Ridge beats pure price-history models like HAR-RV and EWMA because it fuses **forward-looking options market stress (`VIX_Change_5d`, `VIX_Close`)** with **asymmetric equity drawdown/leverage signals (`Ret_Lag1`, `Dist_SMA50_Pct`, `Dist_SMA20_Pct`, `Overnight_Gap_Pct`, `Downside_Vol_5d`)** and **trailing realized volatility (`RV_5d`)**.

---

## 7. Applied Finance Demonstration: Volatility-Targeted Risk Management

To translate volatility forecasting into a real-world portfolio management decision, we simulated a **12% Volatility-Targeted SPY Strategy** strictly out-of-sample on the Held-Out Test period (`H2 2024 – 2025`), dynamically scaling equity exposure each day as `w_t = clip(12% / pred_RV_5d, 0.20, 1.25)` net of **`2 bps`** daily turnover transaction costs:

| Strategy (H2 2024 – 2025 Held-Out Test) | Total Return | Ann. Return | Ann. Volatility | Max Drawdown | Sharpe Ratio | Calmar Ratio |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy & Hold SPY | +28.91% | +18.72% | 17.95% | -18.76% | 1.04 | 1.00 |
| 12% Vol-Targeted SPY (Ridge Forecasts, net 2 bps) | +18.55% | +12.19% | 12.90% | -12.93% | 0.94 | 0.94 |

![Applied Volatility-Targeted Portfolio Backtest](outputs/figures/07_vol_target_risk_backtest.png)

* **Risk-Budget Adherence**: The strategy achieved **`12.90%`** realized annualized volatility — landing within `0.9` percentage points of its `12.0%` mandate while Buy & Hold experienced `17.95%`.
* **Drawdown Protection**: By automatically cutting equity exposure down toward `~20–30%` as Ridge's 5-day volatility forecast surged above `50%` in April 2025, maximum drawdown dropped by **`31.1%`** (`-18.76%` -> `-12.93%`).
* **Honest Trade-Off**: Because SPY staged a rapid V-shaped recovery in mid-2025, temporarily reduced exposure lowered total cumulative return (`+18.55%` vs. `+28.91%`, Sharpe `0.94` vs. `1.04`). In institutional practice, this illustrates why volatility targeting is a **risk-control and drawdown-mitigation tool**, not a free-lunch alpha generator — and can be further enhanced by adding cash Treasury-bill yield on uninvested capital (which we conservatively set to `0%` above).

---

## 8. Phase 2 Extension: Enriched Stress Features, Ridge+GB Blending & 5-Asset Risk Parity

Building on Phase 1's findings, Phase 2 tests two institutional enhancements on the exact same chronological splits (`data/raw/multi_asset_data.csv`, `2,514` trading days × `30` columns):

1. **Enriched Market-Stress Ablation & Ridge+GB Blending**: Adds `10` new strictly causal signals — **VIX Term Structure** (`^VIX / ^VIX3M` contango/backwardation ratio, spread, inversion flag, 5-day change) and **Corporate Credit Spreads** (`HYG − LQD` 1d/5d/21d spread returns, `HYG_RV_5d`, `TLT_RV_5d`, `IWM_SPY_Spread_5d`) — and tunes a **Ridge + Gradient Boosting ensemble** strictly on Validation (`w_ridge ∈ [0.20, 0.80]`).
2. **Multi-Asset 5-ETF Risk-Parity Portfolio**: Trains per-asset Ridge+GB blended 5-day volatility forecasters for **`SPY`**, **`QQQ`**, **`IWM`**, **`TLT`**, and **`GLD`**, and allocates dynamic inverse-volatility risk-parity weights out-of-sample (`H2 2024 – 2025`, net of `2 bps` turnover costs).

### 8.1 SPY Feature Ablation & Ensembling Study (Held-Out Test)

| Model Variant (SPY Held-Out Test) | Test RMSE | Test MAE | Test MAPE | Test R² | Test QLIKE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Naive Persistence (RV_5d) | 11.1427 | 6.5522 | 48.18% | -0.0361 | 1.1059 |
| HAR-RV (Corsi 2009) | 9.7763 | 5.8316 | 45.30% | +0.2024 | 0.6265 |
| Phase 1 Base Ridge (37 feats) | 8.2745 | 5.0267 | 38.72% | +0.4286 | 0.4786 |
| **Phase 1 Base Blend (Ridge+GB)** | 8.2215 | 4.9395 | 38.58% | +0.4359 | 0.4584 |
| Phase 2 Enriched Ridge (+10 stress feats) | 8.3236 | 4.8895 | 35.73% | +0.4218 | 0.5228 |
| Phase 2 Enriched GB (+10 stress feats) | 8.4400 | 4.9317 | 39.00% | +0.4055 | 0.4660 |
| **Phase 2 Enriched Blend (Ridge+GB)** | 8.2813 | 4.8584 | 36.22% | +0.4277 | 0.4894 |

* **Blending Wins Decisively**: Combining linear `Ridge` with non-linear `Gradient Boosting` on the parsimonious 37-feature set (**`Phase 1 Base Blend`**) delivered the best overall **Test RMSE (`8.2215`)**, highest **$R^2$ (`+0.4359`)**, and lowest **QLIKE (`0.4584`)**, improving over standalone Ridge (`8.2745`, QLIKE `0.4786`) and standalone GB (`8.3937`).
* **Honest Ablation of `+10` VIX-Term & Credit Spread Features**: Adding the new stress indicators improved **typical-day accuracy** (`MAE 5.03 -> 4.86`, `MAPE 38.7% -> 36.2%`), and `VIX_Term_Ratio` (#2) and `VIX_Term_Spread` (#4) ranked among the top 4 most influential features on Test permutation importance. However, under extreme tail spikes, the extra correlated macro features did not improve squared-error RMSE (`ΔRMSE vs. Base Ridge = +0.0067`, 95% CI `[-0.217, +0.179]`).

### 8.2 Multi-Asset 5-ETF Volatility Forecasting Performance (Held-Out Test)

| Asset | Asset Class | Ridge/GB Wt | Naive RMSE | HAR-RV RMSE | Blend RMSE | Blend R² | Blend QLIKE | Gain vs. Naive |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **SPY** | U.S. Large-Cap Equities (S&P 500) | 75% / 25% | 11.14 | 9.78 | **8.28** | +0.428 | 0.489 | **-25.7%*** |
| **QQQ** | U.S. Tech / Growth Equities (Nasdaq-100) | 65% / 35% | 12.84 | 11.08 | **9.59** | +0.399 | 0.430 | **-25.3%*** |
| **IWM** | U.S. Small-Cap Equities (Russell 2000) | 25% / 75% | 12.67 | 10.63 | **10.17** | +0.035 | 0.455 | **-19.8%*** |
| **TLT** | U.S. Long-Term Treasury Bonds (20+ Yr) | 25% / 75% | 6.28 | 5.03 | **5.09** | -0.139 | 0.262 | **-18.9%*** |
| **GLD** | Gold Bullion ETF (Inflation / Crisis Hedge) | 20% / 80% | 8.39 | 7.62 | **7.28** | +0.180 | 0.343 | **-13.2%** |

*`*` indicates statistically significant RMSE reduction vs. Naive Persistence under 95% moving-block bootstrap CI (1,000 resamples, 5-day blocks).*

* **Cross-Asset Generalization**: The Ridge+GB Blend beat **Naive Persistence across all 5 asset classes** (`-13.2%` to `-25.7%` RMSE; statistically significant on 4 of 5 ETFs) and beat **HAR-RV** on 4 of 5 ETFs (`SPY`, `QQQ`, `IWM`, `GLD`), matching HAR-RV within `0.06` vol pts on `TLT`.
* **Adaptive Linear vs. Non-Linear Structure**: Large-cap equity indices (`SPY 75%`, `QQQ 65%`) leaned on linear **Ridge** weights (direct linear VIX relationship), while small-caps, long Treasuries, and Gold (`IWM 25%`, `TLT 25%`, `GLD 20%`) relied heavily on non-linear **Gradient Boosting** to model cross-asset volatility spillovers.

![Phase 2 Ablation & Multi-Asset Volatility Forecasting](outputs/figures/08_ablation_and_multi_asset_vol.png)

### 8.3 Out-of-Sample Multi-Asset Risk-Parity Backtest (`H2 2024 – 2025`, Net 2 bps)

| Strategy (H2 2024 – 2025, Net 2 bps) | Total Ret | Ann. Ret | Ann. Vol | Sharpe | Sortino | Max DD | Calmar | Turnover/Day |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Buy & Hold SPY | +28.91% | +18.72% | 17.95% | 1.04 | 0.99 | -18.76% | 1.00 | 0.00% |
| Classic 60/40 (SPY/TLT) | +19.45% | +12.76% | 12.13% | 1.05 | 1.03 | -12.70% | 1.00 | 0.00% |
| Equal-Weight (5 ETFs) | +35.74% | +22.93% | 13.32% | 1.72 | 1.70 | -12.84% | 1.79 | 0.00% |
| Trailing Risk Parity (1/RV22) | +32.70% | +21.06% | 11.63% | 1.81 | 1.77 | -10.59% | 1.99 | 2.78% |
| **ML Forecast Risk Parity** | +34.81% | +22.36% | 11.75% | **1.90** | 1.87 | -10.55% | 2.12 | 2.72% |
| **10% Vol-Targeted ML Risk Parity** | +30.75% | +19.86% | 11.07% | **1.79** | 1.66 | -8.92% | 2.23 | 4.12% |

![Multi-Asset Risk-Parity Equity Curves & Drawdowns](outputs/figures/09_multi_asset_risk_parity_performance.png)

![Dynamic ML Risk-Parity Weights & Efficient Frontier](outputs/figures/10_risk_parity_allocations_and_risk_frontier.png)

### 8.4 Risk Contribution Audit & Bootstrap Statistical Significance

* **Dominant Risk-Adjusted Performance**: **`ML Forecast Risk Parity`** achieved the highest **Sharpe Ratio (`1.90`)** and **Sortino Ratio (`1.87`)** across all 6 strategies — outperforming Buy & Hold SPY (`1.04`), Classic 60/40 (`1.05`), Equal-Weight (`1.72`), and Trailing Risk Parity (`1.81`) while generating higher total return (`+34.81%` vs. `+28.91%` SPY) at **34.5% lower volatility** (`11.75%` vs. `17.95%`) and **43.8% shallower max drawdown** (`-10.55%` vs. `-18.76%`).
* **Bootstrap 95% CIs (1,000 Moving-Block Resamples)**:
  * **ML Risk Parity vs. SPY**: Annualized volatility **`-6.20%`** (95% CI **`[-9.48%, -3.22%]`**, statistically significant).
  * **ML Risk Parity vs. Equal-Weight (5 ETFs)**: Annualized volatility **`-1.56%`** (95% CI **`[-2.57%, -0.72%]`**, statistically significant).
  * **ML Risk Parity vs. Classic 60/40**: Sharpe ratio **`+0.85`** (95% CI **`[+0.16, +1.70]`**, statistically significant!).
* **10% Volatility-Targeted Overlay**: Scaling ML Risk Parity to a `10%` ex-ante volatility target produced **`11.07%`** realized volatility, cut maximum drawdown by **`52.5%`** (`-8.92%`), and achieved the highest **Calmar Ratio (`2.23`)** while still outperforming Buy & Hold SPY on total return (`+30.75%` vs. `+28.91%`).
* **Variance Contribution Audit (Why Inverse-Vol ≠ Full ERC)**:

| Portfolio Strategy | SPY Var Share | QQQ Var Share | IWM Var Share | TLT Var Share | GLD Var Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Equal-Weight (5 ETFs) | 24.7% | 30.2% | 29.9% | 4.9% | 10.4% |
| Trailing Risk Parity (1/RV22) | 30.2% | 27.1% | 23.1% | 8.6% | 11.0% |
| ML Forecast Risk Parity | 31.3% | 26.7% | 24.3% | 6.5% | 11.2% |

Even though ML Risk Parity dynamically shifted average allocations toward `TLT` (`22.5%`) and `GLD` (`20.0%`) — expanding Bonds+Gold to nearly `60%` during the April 2025 selloff — high correlation among the three equity sleeves (`SPY`, `QQQ`, `IWM`) means equities still account for `~82%` of total realized variance. Upgrading from inverse-volatility weighting to full **covariance-based Equal Risk Contribution (ERC)** optimization is the natural institutional next step.

---

## 9. Conclusions & Production Recommendations

### Production Deployment Blueprint

1. **Do NOT deploy daily return-prediction models for directional equity timing**: Across `ARIMA`, `Ridge`, `Random Forest`, and `Gradient Boosting`, no model beat the Naive Random Walk with statistical significance on 1-day `SPY` returns.
2. **DEPLOY the `Ridge + Gradient Boosting` Blended 5-Day Volatility Forecaster**:
   * For **single-asset `SPY` risk monitoring**, the parsimonious **37-feature `Ridge + GB Blend`** achieved the best RMSE (`8.22`) and QLIKE (`0.458`), while adding `VIX_Term_Ratio` & `VIX_Term_Spread` sharpens typical-day MAE (`4.86`) and MAPE (`36.2%`).
   * For **multi-asset portfolio allocation**, the **5-ETF `ML Forecast Risk Parity`** framework delivered a **`1.90` net Sharpe ratio** and **`2.12` Calmar ratio** (`2.23` with the `10%` vol target), decisively dominating Buy & Hold SPY, Classic 60/40, Equal-Weight, and backward-looking Trailing Risk Parity out-of-sample.
3. **Future Institutional Enhancements**:
   * Upgrade inverse-volatility weights to **covariance-based Equal Risk Contribution (ERC)** using Ledoit-Wolf shrinkage covariance matrices so correlated equity sleeves (`SPY`/`QQQ`/`IWM`) do not dominate total variance.
   * Schedule **monthly expanding-window walk-forward refits** with automated QLIKE drift monitoring and incorporate short-term Treasury-bill yield (`SGOV`/`BIL`) on uninvested cash inside volatility-targeted overlays.
