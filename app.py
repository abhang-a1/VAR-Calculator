"""
app.py
======
Streamlit dashboard for the Portfolio VaR Calculator (NSE equities).

Run with:
    streamlit run app.py

Layout
------
Sidebar: portfolio construction inputs (tickers, weights, value, history,
confidence levels, backtest window).

Tabs:
    1. VaR & ES Summary    - headline numbers, return distribution, method
                             comparison table.
    2. Backtesting         - rolling VaR vs. realised P&L, breach plot,
                             Kupiec test, traffic-light verdict.
    3. Stress Testing      - historical crisis replay + hypothetical shocks.
    4. Methodology         - plain-English explanation of Historical
                             Simulation, its assumptions and limitations.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtester import run_backtest
from config import (
    BACKTEST_WINDOW,
    BENCHMARK_TICKER,
    CURRENCY_SYMBOL,
    DEFAULT_HISTORY_PERIOD,
    DEFAULT_TICKERS,
    ES_CONFIDENCE_LEVEL,
    SCALING_HORIZON_DAYS,
    TRAFFIC_LIGHT_BANDS,
    VAR_CONFIDENCE_LEVELS,
)
from data_loader import DataLoaderError, load_benchmark_returns, load_portfolio_data
from stress_test import (
    estimate_portfolio_beta,
    hypothetical_index_shocks,
    replay_historical_scenarios,
)
from var_engine import (
    compute_all_var_methods,
    historical_var_es,
    model_risk_summary,
    portfolio_pnl_series,
    risk_diagnostics,
)


st.set_page_config(
    page_title="NSE Portfolio VaR Calculator",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Helper formatting functions
# ---------------------------------------------------------------------------

def fmt_inr(value: float) -> str:
    """Format a number as ₹ with thousands separators (Indian convention
    not fully implemented for simplicity - standard comma grouping used)."""
    if pd.isna(value):
        return "N/A"
    return f"{CURRENCY_SYMBOL}{value:,.0f}"


def fmt_pct(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


# ---------------------------------------------------------------------------
# Sidebar - portfolio construction inputs
# ---------------------------------------------------------------------------

st.sidebar.title("Portfolio Setup")

tickers_input = st.sidebar.text_area(
    "NSE Tickers (one per line, Yahoo Finance format e.g. RELIANCE.NS)",
    value="\n".join(DEFAULT_TICKERS),
    height=130,
)
tickers = [t.strip().upper() for t in tickers_input.splitlines() if t.strip()]

st.sidebar.caption(
    "Tip: NSE tickers require the '.NS' suffix on Yahoo Finance "
    "(e.g. 'RELIANCE.NS', 'TCS.NS')."
)

weight_mode = st.sidebar.radio(
    "Allocation input method",
    options=["Equal weights", "Custom weights (%)"],
    index=0,
)

if weight_mode == "Custom weights (%)":
    st.sidebar.caption("Enter weights as percentages, one per line, matching ticker order. They will be renormalised to sum to 100%.")
    weights_input = st.sidebar.text_area(
        "Weights (%)",
        value="\n".join(["20"] * len(tickers)) if tickers else "",
        height=130,
    )
    raw_weights = [w.strip() for w in weights_input.splitlines() if w.strip()]
    try:
        weights = [float(w) for w in raw_weights]
    except ValueError:
        st.sidebar.error("Weights must be numeric.")
        weights = [1.0] * len(tickers)
    if len(weights) != len(tickers):
        st.sidebar.warning(
            f"{len(tickers)} tickers but {len(weights)} weights provided - "
            f"using equal weights instead."
        )
        weights = [1.0] * len(tickers)
else:
    weights = [1.0] * len(tickers)

portfolio_value_inr = st.sidebar.number_input(
    "Total Portfolio Value (INR)",
    min_value=10_000.0,
    value=10_000_000.0,
    step=100_000.0,
    format="%.0f",
)

history_period = st.sidebar.selectbox(
    "Price history period",
    options=["2y", "3y", "5y"],
    index=2,
    help="2-5 years of daily adjusted close data, per methodology guidance.",
)

backtest_window = st.sidebar.number_input(
    "Backtest rolling window (trading days)",
    min_value=100,
    max_value=500,
    value=BACKTEST_WINDOW,
    step=10,
)

run_button = st.sidebar.button("Run / Refresh Analysis", type="primary")

st.title("Portfolio Value at Risk Calculator — NSE Equities")
st.caption(
    "Historical Simulation VaR with Parametric and Monte Carlo comparisons, "
    "regulatory backtesting, and crisis stress testing."
)


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="Fetching price data from Yahoo Finance...")
def _cached_load_portfolio(tickers_key, weights_key, value_key, period_key):
    return load_portfolio_data(
        tickers=list(tickers_key),
        weights=list(weights_key),
        portfolio_value_inr=value_key,
        period=period_key,
    )


@st.cache_data(show_spinner="Fetching benchmark (NIFTY 50) data...")
def _cached_load_benchmark(period_key):
    return load_benchmark_returns(BENCHMARK_TICKER, period=period_key)


if "portfolio_data" not in st.session_state:
    st.session_state["portfolio_data"] = None

if run_button or st.session_state["portfolio_data"] is None:
    if not tickers:
        st.error("Please enter at least one NSE ticker in the sidebar.")
        st.stop()
    try:
        st.session_state["portfolio_data"] = _cached_load_portfolio(
            tuple(tickers), tuple(weights), portfolio_value_inr, history_period
        )
    except DataLoaderError as exc:
        st.error(f"Data loading error: {exc}")
        st.stop()

pdata = st.session_state["portfolio_data"]

if pdata.warnings:
    with st.expander("Data quality notes", expanded=False):
        for w in pdata.warnings:
            st.warning(w)

# Recompute P&L series for the (possibly cached) portfolio data.
pnl = portfolio_pnl_series(pdata.returns, pdata.weights, pdata.portfolio_value_inr)

st.markdown(
    f"**Loaded tickers:** {', '.join(pdata.tickers)}  |  "
    f"**Observations:** {len(pdata.returns):,} trading days "
    f"({pdata.returns.index[0].date()} to {pdata.returns.index[-1].date()})"
)


# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------

tab_summary, tab_diagnostics, tab_backtest, tab_stress, tab_methodology = st.tabs(
    ["VaR & ES Summary", "Risk Diagnostics", "Backtesting", "Stress Testing", "Methodology"]
)


# ===========================================================================
# TAB 1: VaR & ES Summary
# ===========================================================================
with tab_summary:
    st.subheader("Headline Risk Metrics — Historical Simulation")

    cols = st.columns(len(VAR_CONFIDENCE_LEVELS) + 1)
    hist_results = {}
    for i, conf in enumerate(VAR_CONFIDENCE_LEVELS):
        result = historical_var_es(pnl, pdata.portfolio_value_inr, conf)
        hist_results[conf] = result
        with cols[i]:
            st.metric(
                label=f"1-Day VaR @ {conf:.0%}",
                value=fmt_inr(result.var_1day_inr),
                delta=fmt_pct(result.var_1day_pct),
                delta_color="off",
            )
            st.metric(
                label=f"{SCALING_HORIZON_DAYS}-Day VaR @ {conf:.0%} (sqrt-time scaled)",
                value=fmt_inr(result.var_10day_inr),
                delta=fmt_pct(result.var_10day_pct),
                delta_color="off",
            )

    # Expected Shortfall card (use the 99% historical result's ES, which is
    # computed at ES_CONFIDENCE_LEVEL regardless of the VaR confidence used
    # to derive it - ES is independent of the VaR confidence level passed in).
    es_result = hist_results[VAR_CONFIDENCE_LEVELS[-1]]
    with cols[-1]:
        st.metric(
            label=f"Expected Shortfall (ES) @ {ES_CONFIDENCE_LEVEL:.1%}",
            value=fmt_inr(es_result.es_inr),
            delta=fmt_pct(es_result.es_pct),
            delta_color="off",
        )
        st.caption(
            "Basel III FRTB standard: 97.5% ES is the regulatory successor "
            "to 99% VaR for internal-models capital, as it captures the "
            "average severity of tail losses, not just the threshold."
        )

    st.info(
        f"**Square-root-of-time scaling note:** the {SCALING_HORIZON_DAYS}-day "
        f"figures above are derived as `1-day VaR × √{SCALING_HORIZON_DAYS}`, "
        f"the Basel regulatory convention for scaling a 1-day VaR to a "
        f"10-day holding period. This assumes i.i.d. (independent, "
        f"identically distributed) daily returns. It is known to be "
        f"**imperfect** for equities because (a) returns exhibit "
        f"**autocorrelation** (volatility clustering / momentum / mean "
        f"reversion), which can make true 10-day losses larger or smaller "
        f"than the scaled figure, and (b) **fat tails** mean extreme "
        f"multi-day losses can be disproportionately more severe than a "
        f"simple square-root scaling implies. See the Methodology tab for "
        f"more detail."
    )

    st.divider()

    # -- Return distribution histogram with VaR cutoffs --------------------
    st.subheader("Portfolio Daily P&L Distribution")

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=pnl,
            nbinsx=80,
            name="Daily P&L (₹)",
            marker_color="steelblue",
            opacity=0.75,
        )
    )
    colors = {0.95: "orange", 0.99: "red"}
    for conf, result in hist_results.items():
        fig.add_vline(
            x=-result.var_1day_inr,
            line_dash="dash",
            line_color=colors.get(conf, "black"),
            annotation_text=f"VaR {conf:.0%}: {fmt_inr(result.var_1day_inr)} loss",
            annotation_position="top",
        )
    fig.add_vline(
        x=-es_result.es_inr,
        line_dash="dot",
        line_color="darkred",
        annotation_text=f"ES {ES_CONFIDENCE_LEVEL:.1%}: {fmt_inr(es_result.es_inr)} loss",
        annotation_position="bottom",
    )
    fig.update_layout(
        xaxis_title="Daily Portfolio P&L (₹)",
        yaxis_title="Frequency (days)",
        bargap=0.02,
        height=450,
    )
    st.plotly_chart(fig, width="stretch")

    st.divider()

    # -- Method comparison table --------------------------------------------
    st.subheader("Method Comparison: Historical, Filtered, Parametric, and Monte Carlo")

    comparison_df = compute_all_var_methods(pnl, pdata.portfolio_value_inr, VAR_CONFIDENCE_LEVELS)
    model_risk_df = model_risk_summary(comparison_df)

    display_df = comparison_df.copy()
    for col in display_df.columns:
        if col.endswith("(₹)"):
            display_df[col] = display_df[col].map(fmt_inr)
        elif col.endswith("(%)"):
            display_df[col] = display_df[col].map(fmt_pct)

    st.dataframe(display_df, width="stretch", hide_index=True)

    st.subheader("Model Risk / Dispersion")
    model_risk_display = model_risk_df.copy()
    for col in model_risk_display.columns:
        if col.endswith("(₹)"):
            model_risk_display[col] = model_risk_display[col].map(fmt_inr)
        elif col.endswith("(%)"):
            model_risk_display[col] = model_risk_display[col].map(fmt_pct)
    st.dataframe(model_risk_display, width="stretch", hide_index=True)

    st.markdown(
        """
**How to read this table — when each method over/underestimates risk:**

- **Historical Simulation** makes no distributional assumption; its accuracy
  depends entirely on whether the lookback window contains a representative
  sample of future tail events. It will **underestimate** risk if the
  lookback window happens to be unusually calm, and can **overestimate**
  risk for a long period after a single historical crisis "ages" through
  the window.
- **Volatility-weighted Historical Simulation** rescales history to current
  EWMA volatility, so it reacts faster to regime changes than plain
  equal-weighted history.
- **Parametric (Variance-Covariance)** assumes Normally distributed returns.
  Equity returns are typically fat-tailed and negatively skewed, so this
  method tends to **underestimate** tail risk (VaR/ES) at high confidence
  levels (99%, 97.5%) relative to Historical Simulation, while being smooth
  and fast to compute.
- **Student-t models** explicitly thicken the tails relative to Normal
  assumptions, which usually gives a more conservative equity-tail view.
- **Bootstrap Monte Carlo** resamples empirical P&L scenarios. It preserves
  the realised distribution but cannot invent an unobserved future crisis.
        """
    )


# ===========================================================================
# TAB 2: Risk Diagnostics
# ===========================================================================
with tab_diagnostics:
    st.subheader("Portfolio Risk Diagnostics")

    diag = risk_diagnostics(
        pdata.returns,
        pdata.weights,
        pdata.portfolio_value_inr,
        pnl,
        confidence=VAR_CONFIDENCE_LEVELS[-1],
    )

    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Annualized Volatility", fmt_pct(diag.annualized_volatility))
    d2.metric("Daily Skewness", f"{diag.skewness:.2f}")
    d3.metric("Excess Kurtosis", f"{diag.excess_kurtosis:.2f}")
    d4.metric(
        "Max Drawdown",
        fmt_pct(diag.max_drawdown_pct),
        help=f"{diag.max_drawdown_start.date()} to {diag.max_drawdown_end.date()}",
    )

    d5, d6, d7 = st.columns(3)
    d5.metric(
        "Worst Day",
        fmt_inr(-diag.worst_day_pnl_inr),
        help=f"Loss on {diag.worst_day.date()}",
    )
    d6.metric(
        f"True {SCALING_HORIZON_DAYS}-Day Historical VaR @ 99%",
        fmt_inr(diag.true_horizon_var_inr),
        fmt_pct(diag.true_horizon_var_pct),
        delta_color="off",
        help="Computed from overlapping compounded 10-day portfolio returns, not sqrt-time scaling.",
    )
    d7.metric(
        f"True {SCALING_HORIZON_DAYS}-Day Historical ES @ 99%",
        fmt_inr(diag.true_horizon_es_inr),
        fmt_pct(diag.true_horizon_es_pct),
        delta_color="off",
    )

    st.info(
        "The true 10-day figures use overlapping compounded historical windows. "
        "They are sample-dependent and serially overlapping, but they are the "
        "right empirical cross-check against square-root-of-time scaling."
    )

    st.divider()

    c_left, c_right = st.columns([1.1, 1])
    with c_left:
        st.subheader("Component Expected Shortfall")
        component_display = diag.component_es.copy()
        component_display["ES Contribution (₹)"] = component_display["ES Contribution (₹)"].map(fmt_inr)
        component_display["Contribution (%)"] = component_display["Contribution (%)"].map(fmt_pct)
        st.dataframe(component_display, width="stretch", hide_index=True)

    with c_right:
        st.subheader("Return Correlation Matrix")
        corr = pdata.returns.corr()
        fig_corr = go.Figure(
            go.Heatmap(
                z=corr.values,
                x=corr.columns,
                y=corr.columns,
                zmin=-1,
                zmax=1,
                zmid=0,
                colorscale="RdBu",
                reversescale=True,
                text=corr.round(2).values,
                texttemplate="%{text}",
                hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
            )
        )
        fig_corr.update_layout(height=420, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_corr, width="stretch")

    portfolio_returns = np.expm1(pdata.returns.to_numpy()) @ pdata.weights
    equity_curve = pd.Series((1 + portfolio_returns).cumprod(), index=pdata.returns.index)
    drawdown = equity_curve / equity_curve.cummax() - 1

    fig_dd = go.Figure()
    fig_dd.add_trace(
        go.Scatter(
            x=drawdown.index,
            y=drawdown.values,
            mode="lines",
            name="Drawdown",
            line=dict(color="firebrick", width=1.5),
        )
    )
    fig_dd.update_layout(
        title="Historical Portfolio Drawdown",
        xaxis_title="Date",
        yaxis_title="Drawdown",
        height=380,
        yaxis_tickformat=".1%",
    )
    st.plotly_chart(fig_dd, width="stretch")


# ===========================================================================
# TAB 3: Backtesting
# ===========================================================================
with tab_backtest:
    st.subheader("Rolling-Window VaR Backtest")

    backtest_conf = st.selectbox(
        "Confidence level to backtest",
        options=VAR_CONFIDENCE_LEVELS,
        format_func=lambda c: f"{c:.0%}",
        index=len(VAR_CONFIDENCE_LEVELS) - 1,  # default to 99%
    )

    try:
        bt = run_backtest(pnl, confidence=backtest_conf, window=int(backtest_window))
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    k = bt.kupiec
    tl = bt.traffic_light

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Observations tested", f"{k.n_observations:,}")
    c2.metric("Breaches (exceptions)", f"{k.n_breaches}")
    c3.metric("Expected breaches", f"{k.expected_breaches:.1f}")
    c4.metric("Breach rate", f"{k.breach_rate:.2%}", help=f"Expected: {k.expected_rate:.2%}")

    light_colors = {"Green": "🟢", "Yellow": "🟡", "Red": "🔴"}
    st.markdown(
        f"### Basel Traffic-Light Zone: {light_colors.get(tl.name, '')} **{tl.name}**"
    )
    st.write(tl.description)
    if tl.multiplier_addon > 0:
        st.write(f"Indicative capital multiplier add-on: **+{tl.multiplier_addon:.2f}**")

    st.markdown("### Kupiec Proportion-of-Failures (POF) Test")
    k1, k2, k3 = st.columns(3)
    k1.metric("LR Statistic", f"{k.lr_statistic:.3f}")
    k2.metric("p-value", f"{k.p_value:.4f}")
    k3.metric("Significance level", f"{k.significance_level:.0%}")
    if k.reject_null:
        st.error(k.verdict)
    else:
        st.success(k.verdict)

    st.latex(
        r"LR_{POF} = -2 \ln\left["
        r"\frac{(1-p)^{n-x} p^{x}}"
        r"{(1-\hat{p})^{n-x} \hat{p}^{x}}"
        r"\right] \sim \chi^2_{1}"
    )
    st.caption(
        r"where $p = 1 - \text{confidence}$ is the expected breach "
        r"probability, $n$ is the number of observations, $x$ is the "
        r"number of breaches, and $\hat{p} = x/n$ is the observed breach rate."
    )

    st.divider()

    # -- Breach plot ---------------------------------------------------------
    st.subheader("Daily P&L vs. Rolling VaR Estimate")

    fig_bt = go.Figure()
    fig_bt.add_trace(
        go.Scatter(
            x=bt.pnl.index, y=bt.pnl.values,
            mode="lines", name="Daily P&L (₹)",
            line=dict(color="steelblue", width=1),
        )
    )
    fig_bt.add_trace(
        go.Scatter(
            x=bt.var_estimate.index, y=-bt.var_estimate.values,
            mode="lines", name=f"-VaR @ {backtest_conf:.0%} (loss threshold)",
            line=dict(color="orange", width=1.5, dash="dash"),
        )
    )
    breach_days = bt.pnl[bt.breaches]
    fig_bt.add_trace(
        go.Scatter(
            x=breach_days.index, y=breach_days.values,
            mode="markers", name="Breach",
            marker=dict(color="red", size=8, symbol="x"),
        )
    )
    fig_bt.update_layout(
        xaxis_title="Date",
        yaxis_title="Daily P&L (₹)",
        height=500,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig_bt, width="stretch")

    st.caption(
        "A 'breach' (red ×) occurs when the realised daily loss exceeds the "
        "VaR estimate that was in force the PREVIOUS day (i.e. estimated "
        "using only data available at that time, avoiding look-ahead bias)."
    )


# ===========================================================================
# TAB 4: Stress Testing
# ===========================================================================
with tab_stress:
    st.subheader("Historical Crisis Scenario Replay")
    st.caption(
        "Each scenario applies the ACTUAL historical daily returns observed "
        "during the named crisis window to the CURRENT portfolio weights "
        "(full revaluation)."
    )

    scenario_results = replay_historical_scenarios(
        pdata.returns, pdata.weights, pdata.portfolio_value_inr
    )

    rows = []
    for r in scenario_results:
        rows.append(
            {
                "Scenario": r.scenario.name,
                "Window": f"{r.scenario.start} – {r.scenario.end}",
                "Trading days available": r.n_days_available,
                "Worst 1-Day Loss": fmt_inr(r.worst_1day_loss_inr) + f" ({fmt_pct(r.worst_1day_loss_pct)})"
                if not np.isnan(r.worst_1day_loss_inr) else "N/A",
                "Worst 10-Day Cumulative Loss": fmt_inr(r.cumulative_10day_loss_inr) + f" ({fmt_pct(r.cumulative_10day_loss_pct)})"
                if not np.isnan(r.cumulative_10day_loss_inr) else "N/A",
                "Full Window Cumulative Loss": fmt_inr(r.cumulative_full_window_loss_inr) + f" ({fmt_pct(r.cumulative_full_window_loss_pct)})"
                if not np.isnan(r.cumulative_full_window_loss_inr) else "N/A",
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    for r in scenario_results:
        if r.coverage_warning:
            st.warning(f"**{r.scenario.name}**: {r.coverage_warning}")

    with st.expander("Scenario descriptions"):
        for r in scenario_results:
            st.markdown(f"**{r.scenario.name}** ({r.scenario.start}–{r.scenario.end}): {r.scenario.description}")

    st.divider()

    st.subheader("Hypothetical NIFTY Shock (Beta-Adjusted)")
    st.caption(
        "A simple linear sensitivity check: estimated portfolio impact = "
        "portfolio beta × hypothetical NIFTY 50 move. Assumes a stable "
        "linear relationship and no correlation breakdown - see "
        "Methodology / README for caveats."
    )

    try:
        benchmark_returns = _cached_load_benchmark(history_period)
        beta = estimate_portfolio_beta(pdata.returns, pdata.weights, benchmark_returns)
        shocks = hypothetical_index_shocks(beta, pdata.portfolio_value_inr)

        st.metric("Estimated Portfolio Beta to NIFTY 50", f"{beta:.2f}")

        shock_rows = []
        for s in shocks:
            shock_rows.append(
                {
                    "NIFTY 50 Shock": fmt_pct(s.nifty_shock_pct, 0),
                    "Portfolio Beta": f"{s.portfolio_beta:.2f}",
                    "Estimated Portfolio Shock": fmt_pct(s.estimated_portfolio_shock_pct),
                    "Estimated ₹ Impact": fmt_inr(s.estimated_portfolio_impact_inr),
                }
            )
        st.dataframe(pd.DataFrame(shock_rows), width="stretch", hide_index=True)
    except (DataLoaderError, ValueError) as exc:
        st.warning(f"Could not compute beta-adjusted shocks: {exc}")


# ===========================================================================
# TAB 5: Methodology
# ===========================================================================
with tab_methodology:
    st.subheader("Methodology: Historical Simulation VaR")

    st.markdown(
        f"""
### What is Historical Simulation?

Historical Simulation estimates portfolio risk by asking: **"What would have
happened to TODAY's portfolio if each of the last N trading days' market
moves recurred tomorrow?"**

Concretely, for each historical trading day, we take the vector of actual
daily returns experienced by every asset in the portfolio on that day, apply
it to the **current** portfolio weights, and compute the resulting
hypothetical P&L. Repeating this for every day in the lookback window
produces an empirical distribution of {len(pdata.returns):,} possible
"tomorrow" outcomes. VaR at confidence level *c* is then simply the
**(1-c) percentile of this empirical distribution** — e.g. the 95% VaR is
the 5th-percentile loss, meaning 5% of historical days were worse than this.

This is **"full revaluation"**: we do not linearise or approximate the
portfolio's sensitivity to market moves (as the Parametric method does) — we
literally recompute the portfolio's P&L under each historical scenario.

### Key Assumptions

1. **Stationarity**: the statistical properties of returns (volatility,
   correlations, tail behaviour) observed over the lookback window are
   assumed to be representative of the near future. If the market regime
   has genuinely changed (e.g. a structural shift in volatility), historical
   data may not be representative.

2. **Equal weighting of past observations**: every day in the lookback
   window is treated as equally likely to "recur" — a crash 4 years ago
   counts exactly as much as yesterday. This is simple and transparent, but
   means the model reacts SLOWLY to changing market conditions (a
   volatility spike doesn't increase VaR until it has happened, and a VaR
   measured the day after a crash can remain elevated for the full length of
   the lookback window even if markets have since calmed — sometimes called
   the "ghosting effect").

3. **Lookback window sensitivity**: results can change materially depending
   on the chosen history length ({DEFAULT_HISTORY_PERIOD} default here, vs.
   2-5 years as configurable). A longer window captures more tail events
   (more conservative) but may include stale, no-longer-relevant regimes; a
   shorter window is more "current" but may simply not contain a crisis at
   all, understating tail risk.

4. **No look-ahead bias in backtesting**: the rolling backtest in this tool
   strictly uses only data available BEFORE each test date to estimate that
   date's VaR.

5. **Fixed current weights applied to past returns**: this assumes the
   portfolio composition today is what would have been held throughout the
   historical window — i.e., it measures the risk of the CURRENT portfolio,
   not the historical portfolio's actual past performance.

### Formulas Reference

**Historical VaR** (1-day, confidence *c*):
""")
    st.latex(r"VaR_c = -\,\text{Quantile}_{1-c}(\text{PnL})")

    st.markdown("**Expected Shortfall (ES / CVaR)** at confidence *c*:")
    st.latex(r"ES_c = -\,\mathbb{E}\left[\,\text{PnL} \;\middle|\; \text{PnL} \leq \text{Quantile}_{1-c}(\text{PnL})\,\right]")

    st.markdown("**Square-root-of-time scaling** to an N-day horizon:")
    st.latex(r"VaR_N = VaR_1 \times \sqrt{N}")

    st.markdown("**Parametric (Normal) VaR:**")
    st.latex(r"VaR_c = -\left(\mu + \sigma \cdot z_{1-c}\right)")

    st.markdown("**Kupiec POF test statistic** (see Backtesting tab):")
    st.latex(
        r"LR_{POF} = -2 \ln\left["
        r"\frac{(1-p)^{n-x} p^{x}}"
        r"{(1-\hat{p})^{n-x} \hat{p}^{x}}"
        r"\right] \sim \chi^2_{1}"
    )

    st.markdown(
        """
### Limitations of this implementation (see README for full discussion)

- Equal-weighting of historical observations (no volatility weighting /
  EWMA / GARCH).
- Square-root-of-time scaling rather than a true N-day Historical Simulation.
- Beta-based stress sensitivity assumes stable, linear relationships and no
  correlation breakdown in a crisis.
- Monte Carlo simulation here is fitted to a Normal distribution; richer
  distributions (Student-t, skew-t) would better capture fat tails.

These are intentional simplifications appropriate for a portfolio-level demo
and are discussed further, with suggested extensions, in the project README.
        """
    )
