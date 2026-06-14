# Portfolio Value at Risk (VaR) Calculator — NSE Equities

A production-quality, methodology-driven **Historical Simulation VaR
calculator** for Indian equity portfolios, built as a portfolio project for
a Market Risk / Data Analytics role. The goal is not just to compute a
number, but to demonstrate the **risk methodology and judgement** behind
every choice — every non-trivial decision is documented inline as if
defending it to a risk committee.

---

## 1. Project Overview

The tool lets a user:

1. Build a portfolio of NSE-listed equities (e.g. `RELIANCE.NS`,
   `HDFCBANK.NS`, `INFY.NS`, `TCS.NS`, `ICICIBANK.NS`) with custom or equal
   weights and a total INR portfolio value.
2. Pull 2–5 years of daily adjusted-close prices from Yahoo Finance.
3. Compute **1-day and 10-day Value at Risk (VaR)** at 95% and 99%
   confidence, and **97.5% Expected Shortfall (ES / CVaR)**, using
   **Historical Simulation** (full revaluation — no parametric shortcuts).
4. Compare Historical Simulation against stronger alternative models:
   **EWMA volatility-weighted Historical Simulation**, **Parametric Normal**,
   **Parametric Student-t**, **Normal Monte Carlo**, **Student-t Monte Carlo**,
   and **Bootstrap Monte Carlo**.
5. **Backtest** the VaR model on a rolling 250-day basis, run the **Kupiec
   Proportion-of-Failures test**, and classify results using the **Basel
   traffic-light system**.
6. **Stress test** the current portfolio against historical crisis windows
   (2008 GFC proxy, IL&FS/NBFC crisis 2018, COVID crash 2020) and simple
   beta-adjusted hypothetical NIFTY shocks.
7. Review desk-level **risk diagnostics**: annualized volatility, skewness,
   excess kurtosis, max drawdown, true overlapping 10-day Historical VaR/ES,
   and component Expected Shortfall by holding.
8. Explore all of the above in an interactive **Streamlit dashboard**, with
   a dedicated "Methodology" tab.

---

## 2. Project Structure

```
var_calculator/
├── config.py        # All constants & assumptions (confidence levels,
│                     # lookback windows, crisis date ranges, Basel bands)
├── data_loader.py    # Yahoo Finance data fetch, cleaning, alignment
├── var_engine.py     # Historical / Parametric / Monte Carlo VaR & ES
├── backtester.py     # Rolling backtest, Kupiec POF test, traffic-light
├── stress_test.py    # Historical scenario replay & hypothetical shocks
├── app.py            # Streamlit dashboard
├── cli.py            # Terminal / command-line report (no browser needed)
├── requirements.txt
└── README.md
```

---

## 3. Methodology Summary

### 3.1 Data Preparation

- **Source**: Yahoo Finance via `yfinance`, using `auto_adjust=True` so
  prices already reflect splits and dividends (no manual corporate-action
  adjustment needed).
- **Returns**: Daily **log returns**, `r_t = ln(P_t / P_{t-1})` — the
  standard market-risk convention (approximately additive, more symmetric).
- **Alignment across tickers**: Each ticker's series is downloaded
  independently. Isolated 1–2 day gaps are forward-filled (handles
  data-vendor glitches without manufacturing large fake returns). The
  return matrix is then built on the **intersection (inner join)** of all
  tickers' trading dates — every row is a real, simultaneous market
  scenario. A minimum of 250 overlapping observations (~1 trading year) is
  enforced.
- **Bad tickers**: Tickers that fail to load (typos, delistings, missing
  `.NS` suffix) are excluded with a clear warning rather than crashing the
  app or silently corrupting the portfolio.

### 3.2 Historical Simulation VaR (primary method)

For each historical day, the **actual** return vector experienced by all
assets that day is applied to the **current** portfolio weights, producing
one hypothetical P&L observation. The data layer stores log returns for
statistical stability, but the VaR engine converts them back to simple
returns before P&L revaluation:

```
R_i,t = exp(r_i,t) - 1
PnL_t = PortfolioValue × Σ_i weight_i × R_i,t
```

That is the exact full-revaluation calculation for a linear cash-equity
portfolio. VaR is the empirical quantile of this distribution; ES is the
average of the tail beyond that quantile.

```
VaR_c = -Quantile_{1-c}(PnL)
ES_c  = -E[ PnL | PnL <= Quantile_{1-c}(PnL) ]
```

- VaR computed at **95% and 99%** confidence.
- ES computed at **97.5%** — the **Basel III FRTB** standard that replaces
  99% VaR for internal-models capital, because ES captures the *severity*
  of tail losses, not just the threshold.

### 3.3 Square-Root-of-Time Scaling (1-day → 10-day)

```
VaR_10day = VaR_1day × √10
```

This is the **Basel regulatory convention** for scaling to a 10-day holding
period, derived under the assumption that daily returns are i.i.d.
(independent, identically distributed). It is **explicitly flagged in the
dashboard as a simplifying convention**, because:

- **Autocorrelation**: volatility clustering, momentum, or mean reversion in
  equity returns means multi-day losses don't necessarily scale with
  √time.
- **Fat tails**: the shape of the 1-day return distribution may not be
  preserved under time-aggregation, so extreme 10-day moves can be
  disproportionately worse than √10 scaling implies.

The app also computes a **true overlapping 10-day Historical VaR/ES** by
compounding realised 10-day portfolio return windows. This is not a perfect
capital measure because the windows overlap and are not independent, but it
is a valuable empirical cross-check against square-root-of-time scaling.

### 3.5 Risk Diagnostics & Component ES

The dashboard and CLI report additional metrics a risk manager would expect
before trusting a VaR number:

- Annualized realised volatility, daily skewness, and excess kurtosis.
- Worst/best daily P&L and max historical drawdown.
- True overlapping 10-day Historical VaR and ES.
- Component Expected Shortfall: each holding's average P&L contribution on
  portfolio tail days, reconciled back to total ES.

### 3.6 Comparison Methods

| Method | Assumption | Tends to... |
|---|---|---|
| Historical Simulation | Future resembles a resample of the lookback window | Accurate if window contains representative tail events; can be stale ("ghosting") |
| Volatility-Weighted Historical | Historical P&L is rescaled by current vs. historical EWMA volatility | React faster to volatility regimes; may overreact to short spikes |
| Parametric (Variance-Covariance) | P&L is Normally distributed | **Underestimate** tail risk for fat-tailed, skewed equity returns; fast & smooth |
| Parametric Student-t | P&L has fat-tailed Student-t distribution | More conservative than Normal in the tails; still assumes stable distribution shape |
| Monte Carlo (Normal / Student-t) | Simulate from fitted parametric distributions | Useful simulation framework; Student-t version better reflects fat tails |
| Bootstrap Monte Carlo | Resample historical P&L scenarios | Non-parametric and intuitive; cannot invent unseen crises |

The report also includes a **Model Risk / Dispersion** table showing the
lowest/highest VaR estimate and the method driving the most conservative
number. This is deliberately included because a serious risk process should
surface model disagreement instead of hiding it.

### 3.7 Backtesting

- **Rolling window**: VaR is re-estimated each day using only the prior 250
  trading days (no look-ahead bias), and compared to the *next* day's
  realised P&L.
- **Kupiec POF test**: tests whether the observed breach rate is
  statistically consistent with the stated VaR confidence level (chi-squared,
  1 d.o.f.).

```
LR_POF = -2 ln[ (1-p)^(n-x) p^x / (1-x/n)^(n-x) (x/n)^x ]   ~ χ²(1)
```

where `p = 1 - confidence`, `n` = observations, `x` = breaches.

- **Basel traffic-light** (250-day window, 99% VaR, expected breaches = 2.5):

| Zone | Breaches | Implication |
|---|---|---|
| 🟢 Green | 0–4 | Model consistent with stated confidence |
| 🟡 Yellow | 5–9 | Increased scrutiny, possible capital add-on (0.40–0.85) |
| 🔴 Red | 10+ | Model likely understates risk; max add-on, mandatory review |

### 3.8 Stress Testing

- **Historical scenario replay**: actual returns from named crisis windows
  (2008 GFC proxy, IL&FS/NBFC 2018, COVID 2020) applied to current weights
  using the same simple-return revaluation as VaR. Data-availability gaps
  are flagged, not hidden.
- **Hypothetical shocks**: NIFTY −5% / −10%, translated to a portfolio
  impact via `portfolio_beta × shock`. Linear, instantaneous approximation —
  ignores correlation breakdown in real crises.

---

## 4. How to Run

### Option A: Terminal report + HTML dashboard (no Streamlit needed)

```bash
cd var_calculator
pip install -r requirements.txt
python cli.py
```

Run with **no arguments** and the script prompts you interactively for your
own tickers, weights, portfolio value, history period and backtest settings
— there is no built-in demo portfolio. It then asks whether to create the
dashboard as **HTML**, **Excel**, or **both**. The terminal report is always
printed; the generated files are:

- `var_dashboard.html` — responsive, self-contained interactive Plotly risk pack.
- `var_risk_pack.xlsx` — offline Excel workbook with summary, model comparison,
  model-risk dispersion, component ES, scenarios, shocks, P&L, returns, and
  backtest sheets.

For scripted / non-interactive use, pass everything as command-line
arguments:

```bash
python cli.py --tickers RELIANCE.NS TCS.NS INFY.NS --weights 50 30 20 \
    --value 5000000 --period 5y --backtest-confidence 0.95 \
    --report-format both --outdir reports/
```

Use `--report-format html`, `--report-format excel`, or `--report-format both`
to choose the output. Use `--no-dashboard` to skip file generation. Run
`python cli.py --help` for all options.

### Option B: Streamlit dashboard

```bash
cd var_calculator
pip install -r requirements.txt
streamlit run app.py
```

The app will open in your browser (default `http://localhost:8501`). Enter
NSE tickers (with `.NS` suffix) in the sidebar, set weights and portfolio
value, and click **Run / Refresh Analysis**.

### Run Tests

```bash
cd var_calculator
python -m unittest discover -s tests
```

### Screenshots

> _Add screenshots here after running the app, e.g.:_
>
> - `screenshots/summary_tab.png` — VaR & ES summary cards and distribution
>   histogram
> - `screenshots/backtest_tab.png` — rolling VaR vs. P&L with breach markers
> - `screenshots/stress_tab.png` — crisis scenario and hypothetical shock
>   tables
> - `screenshots/methodology_tab.png` — methodology explanation

---

## 5. Limitations & Next Steps

This implementation deliberately favours **clarity and auditability** over
sophistication. Documented extensions a production model would consider:

1. **Volatility-weighted Historical Simulation (Hull–White / age-weighting)**
   — weight historical observations by current vs. historical volatility
   (or by recency, à la Boudoukh-Richardson-Whitelaw) so the model reacts
   faster to changing volatility regimes without discarding tail history.
2. **EWMA / GARCH volatility models** — for the Parametric and Monte Carlo
   methods, replace the simple sample standard deviation with an
   exponentially-weighted or GARCH(1,1) conditional volatility estimate,
   capturing volatility clustering. EWMA-filtered Historical Simulation is
   now included; GARCH remains the next production-grade extension.
3. **Fat-tailed Monte Carlo** — simulate from a Student-t or skew-t
   distribution (or bootstrap from historical residuals) instead of Normal,
   to better capture tail risk in the Monte Carlo method. Student-t and
   bootstrap Monte Carlo are now included; skew-t remains a future extension.
4. **True N-day Historical Simulation** — use overlapping N-day return
   windows directly rather than √time scaling, with appropriate adjustment
   for the reduced effective sample size. A 10-day overlapping version is
   included as a diagnostic cross-check; production capital use would need
   stronger statistical treatment.
5. **Correlation breakdown in stress testing** — model how correlations
   between holdings tend toward 1 in a crisis, rather than relying on a
   single stable beta.
6. **Multi-asset-class support** — extend beyond equities to bonds,
   derivatives (requiring proper Greeks-based revaluation for non-linear
   instruments), and FX.
7. **Liquidity-adjusted VaR** — incorporate bid-ask spreads / market depth
   for less liquid NSE small/mid-caps.
8. **Component / Incremental VaR** — decompose portfolio VaR into
   contributions from individual holdings to support risk-based position
   sizing.

---

## 6. Disclaimer

This tool is for educational / portfolio-demonstration purposes. It is not
investment advice, and its risk estimates should not be used for actual
trading or capital decisions without independent validation.
