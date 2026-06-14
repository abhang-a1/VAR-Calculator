"""
stress_test.py
================
Scenario / stress testing for the portfolio.

Why stress testing complements VaR (for risk committee review)
-------------------------------------------------------------------
VaR and ES, even Historical Simulation, are fundamentally backward-looking
statistical summaries of "normal" historical variation (plus whatever tail
events happen to be IN the lookback window). Stress testing answers a
different question: "what would happen to TODAY's portfolio if a SPECIFIC,
named, severe event recurred?" This is required by regulators (e.g. Basel
Pillar 2, ICAAP) precisely because VaR can understate risk when the lookback
window does not contain a sufficiently severe historical episode, or when a
plausible future scenario has no exact historical analogue.

This module implements two complementary approaches:

1. HISTORICAL SCENARIO REPLAY: take the ACTUAL daily returns experienced by
   each asset during a named historical crisis window, and apply them to
   TODAY's portfolio weights (full revaluation, same logic as Historical
   Simulation VaR but restricted to a specific crisis date range).

2. HYPOTHETICAL SHOCKS: apply a simple, instantaneous shock to the
   benchmark index (e.g. NIFTY -10%) and translate it to a portfolio-level
   impact via each holding's estimated BETA to the benchmark. This is a
   simplified "sensitivity" stress test - it assumes a stable linear
   relationship between each stock and the index, which may break down in
   genuine crisis conditions (correlations tend to rise towards 1 in a
   crash - "correlation breakdown"), a limitation noted in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from config import CRISIS_WINDOWS, CrisisWindow, HYPOTHETICAL_NIFTY_SHOCKS


@dataclass
class HistoricalScenarioResult:
    """Result of replaying one historical crisis window."""

    scenario: CrisisWindow
    n_days_available: int
    n_days_requested: int
    coverage_warning: str | None
    worst_1day_loss_inr: float
    worst_1day_loss_pct: float
    worst_1day_date: pd.Timestamp | None
    cumulative_10day_loss_inr: float
    cumulative_10day_loss_pct: float
    cumulative_full_window_loss_inr: float
    cumulative_full_window_loss_pct: float


@dataclass
class HypotheticalShockResult:
    """Result of a beta-adjusted hypothetical index shock."""

    nifty_shock_pct: float
    portfolio_beta: float
    estimated_portfolio_shock_pct: float
    estimated_portfolio_impact_inr: float


def replay_historical_scenarios(
    returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value_inr: float,
    scenarios: list[CrisisWindow] = CRISIS_WINDOWS,
) -> list[HistoricalScenarioResult]:
    """Replay each named crisis window against the current portfolio.

    For each scenario, we slice the historical return matrix to the
    scenario's date range, apply CURRENT portfolio weights to each day's
    return vector (full revaluation - identical methodology to the
    Historical Simulation VaR P&L construction), and summarise:

    - the worst single-day loss within the window,
    - the worst 10-consecutive-trading-day cumulative loss within the
      window (a rolling sum of daily portfolio log returns, converted to ₹),
    - the cumulative loss over the ENTIRE scenario window.

    Data availability caveat
    --------------------------
    If the user's chosen tickers do not have price history extending back
    to a given crisis window (e.g. a stock that listed after 2018), that
    scenario is either UNAVAILABLE (zero overlapping days) or PARTIALLY
    available. We surface this explicitly via ``coverage_warning`` rather
    than silently producing a misleadingly small "loss" based on a
    truncated window.

    Parameters
    ----------
    returns : pd.DataFrame
        Full historical daily log returns (as loaded by
        ``data_loader.load_portfolio_data``), columns aligned to ``weights``.
    weights : np.ndarray
        Current portfolio weights.
    portfolio_value_inr : float
        Current portfolio value in INR.
    scenarios : list[CrisisWindow]
        Crisis windows to replay (default: ``config.CRISIS_WINDOWS``).

    Returns
    -------
    list[HistoricalScenarioResult]
    """
    results: list[HistoricalScenarioResult] = []

    for scenario in scenarios:
        start = pd.Timestamp(scenario.start)
        end = pd.Timestamp(scenario.end)

        mask = (returns.index >= start) & (returns.index <= end)
        window_returns = returns.loc[mask]

        n_requested = int(np.busday_count(scenario.start, scenario.end))
        n_available = len(window_returns)

        coverage_warning = None
        if n_available == 0:
            coverage_warning = (
                f"No overlapping price history for the selected tickers "
                f"during {scenario.name} ({scenario.start} to "
                f"{scenario.end}). This scenario cannot be evaluated for "
                f"the current portfolio."
            )
            results.append(
                HistoricalScenarioResult(
                    scenario=scenario,
                    n_days_available=0,
                    n_days_requested=n_requested,
                    coverage_warning=coverage_warning,
                    worst_1day_loss_inr=float("nan"),
                    worst_1day_loss_pct=float("nan"),
                    worst_1day_date=None,
                    cumulative_10day_loss_inr=float("nan"),
                    cumulative_10day_loss_pct=float("nan"),
                    cumulative_full_window_loss_inr=float("nan"),
                    cumulative_full_window_loss_pct=float("nan"),
                )
            )
            continue

        if n_available < n_requested * 0.5:
            coverage_warning = (
                f"Only {n_available} of ~{n_requested} expected trading "
                f"days are available for {scenario.name} - results may "
                f"understate the true historical impact for this scenario."
            )

        port_returns = np.expm1(window_returns.to_numpy()) @ weights
        port_pnl = port_returns * portfolio_value_inr

        worst_idx = int(np.argmin(port_pnl))
        worst_1day_loss_inr = -port_pnl[worst_idx]
        worst_1day_date = window_returns.index[worst_idx]

        # Worst 10-consecutive-day compounded loss.
        if n_available >= 10:
            rolling_return = (
                pd.Series(1.0 + port_returns, index=window_returns.index)
                .rolling(window=10)
                .apply(np.prod, raw=True)
                - 1.0
            )
            worst_10day = -rolling_return.min() * portfolio_value_inr
        else:
            worst_10day = -(np.prod(1.0 + port_returns) - 1.0) * portfolio_value_inr

        cumulative_full = -(np.prod(1.0 + port_returns) - 1.0) * portfolio_value_inr

        results.append(
            HistoricalScenarioResult(
                scenario=scenario,
                n_days_available=n_available,
                n_days_requested=n_requested,
                coverage_warning=coverage_warning,
                worst_1day_loss_inr=worst_1day_loss_inr,
                worst_1day_loss_pct=worst_1day_loss_inr / portfolio_value_inr,
                worst_1day_date=worst_1day_date,
                cumulative_10day_loss_inr=worst_10day,
                cumulative_10day_loss_pct=worst_10day / portfolio_value_inr,
                cumulative_full_window_loss_inr=cumulative_full,
                cumulative_full_window_loss_pct=cumulative_full / portfolio_value_inr,
            )
        )

    return results


def estimate_portfolio_beta(
    returns: pd.DataFrame,
    weights: np.ndarray,
    benchmark_returns: pd.Series,
) -> float:
    """Estimate the portfolio's beta to the benchmark (e.g. NIFTY 50).

    Methodology
    -----------
    Beta is estimated per-asset via OLS slope (covariance / variance) of
    each asset's returns against benchmark returns over the overlapping
    history, then aggregated to a PORTFOLIO beta as the weighted average of
    individual asset betas:

        beta_i = Cov(r_i, r_benchmark) / Var(r_benchmark)
        beta_portfolio = Σ w_i * beta_i

    This weighted-average approach is mathematically equivalent to
    regressing the portfolio return series directly on the benchmark
    (both give the weighted-average covariance divided by benchmark
    variance), but computing per-asset betas additionally allows the
    dashboard to show which holdings drive the portfolio's market
    sensitivity.

    Parameters
    ----------
    returns : pd.DataFrame
        Portfolio asset daily log returns.
    weights : np.ndarray
        Current portfolio weights.
    benchmark_returns : pd.Series
        Benchmark (e.g. NIFTY 50) daily log returns.

    Returns
    -------
    float
        Portfolio beta to the benchmark.
    """
    aligned = returns.join(benchmark_returns.rename("__benchmark__"), how="inner")
    if len(aligned) < 30:
        raise ValueError(
            "Insufficient overlapping history between portfolio and "
            "benchmark to estimate beta (need at least 30 observations)."
        )

    bench = aligned["__benchmark__"].to_numpy()
    bench_var = np.var(bench, ddof=1)
    if bench_var == 0:
        raise ValueError("Benchmark return series has zero variance.")

    betas = np.empty(len(weights))
    for i, col in enumerate(returns.columns):
        asset = aligned[col].to_numpy()
        cov = np.cov(asset, bench, ddof=1)[0, 1]
        betas[i] = cov / bench_var

    return float(np.dot(weights, betas))


def hypothetical_index_shocks(
    portfolio_beta: float,
    portfolio_value_inr: float,
    shocks: list[float] = HYPOTHETICAL_NIFTY_SHOCKS,
) -> list[HypotheticalShockResult]:
    """Translate hypothetical NIFTY index shocks into portfolio impacts.

    For each hypothetical index move ``shock`` (e.g. -0.10 for -10%), the
    estimated portfolio return impact is:

        portfolio_shock = beta_portfolio * shock

    This is a first-order (linear) sensitivity approximation. It assumes:
    - the portfolio's beta is STABLE under large moves (in practice, betas
      can shift in stressed markets - "correlation breakdown"),
    - no second-order (convexity) or idiosyncratic effects beyond beta,
    - the shock is INSTANTANEOUS (no time for rebalancing or feedback
      effects).

    These simplifications are appropriate for a quick "what-if" sensitivity
    check but should NOT be treated as a substitute for full-revaluation
    historical scenario replay (see ``replay_historical_scenarios``).

    Parameters
    ----------
    portfolio_beta : float
        Portfolio beta to the benchmark index (see
        ``estimate_portfolio_beta``).
    portfolio_value_inr : float
        Current portfolio value in INR.
    shocks : list[float]
        Hypothetical index shocks as decimals (e.g. [-0.05, -0.10]).

    Returns
    -------
    list[HypotheticalShockResult]
    """
    results = []
    for shock in shocks:
        portfolio_shock = portfolio_beta * shock
        results.append(
            HypotheticalShockResult(
                nifty_shock_pct=shock,
                portfolio_beta=portfolio_beta,
                estimated_portfolio_shock_pct=portfolio_shock,
                estimated_portfolio_impact_inr=portfolio_shock * portfolio_value_inr,
            )
        )
    return results
