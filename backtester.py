"""
backtester.py
==============
Rolling-window VaR backtesting, Kupiec POF test, and Basel traffic-light
classification.

Why backtesting matters (for risk committee review)
------------------------------------------------------
A VaR model is only useful if its STATED confidence level matches its
REALISED performance. A 99% VaR model should, by construction, be exceeded
("breached") by actual losses on roughly 1% of days. Backtesting checks
this empirically and is a REGULATORY REQUIREMENT (Basel internal models
approach) for any VaR model used for capital purposes.

This module:
1. Re-estimates 1-day Historical Simulation VaR on a ROLLING basis (using
   only data available up to each day - no look-ahead bias).
2. Compares each day's REALISED P&L to the PRIOR day's VaR estimate to
   identify "breaches" (exceptions).
3. Runs the Kupiec Proportion-of-Failures (POF) test to assess whether the
   observed breach rate is statistically consistent with the stated
   confidence level.
4. Classifies the result using the Basel traffic-light system.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    BACKTEST_WINDOW,
    KUPIEC_SIGNIFICANCE,
    TRAFFIC_LIGHT_BANDS,
    TrafficLightBand,
)


@dataclass
class KupiecTestResult:
    """Result of the Kupiec Proportion-of-Failures (POF) test.

    The Kupiec test (Kupiec, 1995, "Techniques for Verifying the Accuracy
    of Risk Measurement Models") asks: given ``n`` observations and ``x``
    breaches, is the observed failure rate ``x/n`` statistically
    distinguishable from the EXPECTED failure rate ``(1 - confidence)``
    implied by the model's stated VaR confidence level?

    The test statistic is a likelihood-ratio statistic:

        LR_POF = -2 * ln[ (1-p)^(n-x) * p^x / ((1 - x/n)^(n-x) * (x/n)^x) ]

    where ``p = 1 - confidence`` is the expected breach probability. Under
    the null hypothesis (model is correctly calibrated), LR_POF is
    asymptotically chi-squared distributed with 1 degree of freedom.
    """

    n_observations: int
    n_breaches: int
    expected_breaches: float
    breach_rate: float
    expected_rate: float
    lr_statistic: float
    p_value: float
    significance_level: float
    reject_null: bool
    verdict: str


@dataclass
class BacktestResult:
    """Full backtest output: time series + summary statistics."""

    pnl: pd.Series  # realised daily P&L over the test period (INR)
    var_estimate: pd.Series  # rolling 1-day VaR estimate, as a positive INR loss
    breaches: pd.Series  # boolean series, True where pnl < -var_estimate
    confidence: float
    kupiec: KupiecTestResult
    traffic_light: TrafficLightBand


def rolling_historical_var(
    pnl: pd.Series,
    confidence: float,
    window: int = BACKTEST_WINDOW,
) -> pd.Series:
    """Compute a rolling, point-in-time Historical Simulation 1-day VaR.

    For each day ``t`` (starting once ``window`` observations are
    available), VaR is estimated using only P&L observations from
    ``[t-window, t-1]`` - i.e. STRICTLY PRIOR data, avoiding look-ahead
    bias. This rolling estimate is what would have been "on the books" the
    day before, and is what realised P&L on day ``t`` is tested against.

    Parameters
    ----------
    pnl : pd.Series
        Full historical daily portfolio P&L (INR), chronologically ordered.
    confidence : float
        VaR confidence level (e.g. 0.99).
    window : int
        Rolling lookback window in trading days (default 250, per
        ``config.BACKTEST_WINDOW``).

    Returns
    -------
    pd.Series
        Rolling 1-day VaR as a POSITIVE number (magnitude of loss),
        indexed to align with ``pnl`` (NaN for the initial ``window``
        days where insufficient history exists).
    """
    alpha = 1 - confidence

    def _var_from_window(x: np.ndarray) -> float:
        return -np.quantile(x, alpha)

    rolling_var = pnl.rolling(window=window).apply(_var_from_window, raw=True)
    # Shift by 1: VaR estimated from days [t-window, t-1] applies to day t.
    rolling_var = rolling_var.shift(1)
    rolling_var.name = "var_estimate"
    return rolling_var


def kupiec_pof_test(
    n_observations: int,
    n_breaches: int,
    confidence: float,
    significance_level: float = KUPIEC_SIGNIFICANCE,
) -> KupiecTestResult:
    """Run the Kupiec Proportion-of-Failures (unconditional coverage) test.

    Parameters
    ----------
    n_observations : int
        Number of days in the backtest with a valid VaR estimate.
    n_breaches : int
        Number of days where realised loss exceeded the VaR estimate.
    confidence : float
        Stated VaR confidence level (e.g. 0.99 -> expected breach rate 1%).
    significance_level : float
        Significance level for the chi-squared test (default 5%).

    Returns
    -------
    KupiecTestResult
    """
    p = 1 - confidence  # expected breach probability
    n = n_observations
    x = n_breaches
    observed_rate = x / n if n > 0 else np.nan
    expected_breaches = p * n

    if n <= 0:
        log_likelihood_ratio = np.nan
    elif x == 0:
        log_likelihood_ratio = -2 * n * np.log(1 - p)
    elif x == n:
        log_likelihood_ratio = -2 * n * np.log(p)
    else:
        # Work in log space to avoid underflow when n is large.
        null_log_likelihood = (n - x) * np.log(1 - p) + x * np.log(p)
        mle_log_likelihood = (
            (n - x) * np.log(1 - observed_rate)
            + x * np.log(observed_rate)
        )
        log_likelihood_ratio = -2 * (null_log_likelihood - mle_log_likelihood)

    # LR_POF ~ chi-squared(1) under H0. p-value = P(chi2_1 > LR_POF).
    p_value = 1 - stats.chi2.cdf(log_likelihood_ratio, df=1) if n > 0 else np.nan
    reject_null = p_value < significance_level

    if reject_null:
        if observed_rate > p:
            verdict = (
                "REJECT: breach rate is statistically HIGHER than expected - "
                "the model likely UNDERSTATES risk."
            )
        else:
            verdict = (
                "REJECT: breach rate is statistically LOWER than expected - "
                "the model likely OVERSTATES risk (overly conservative)."
            )
    else:
        verdict = (
            "FAIL TO REJECT: breach rate is statistically consistent with "
            "the stated confidence level."
        )

    return KupiecTestResult(
        n_observations=n,
        n_breaches=x,
        expected_breaches=expected_breaches,
        breach_rate=observed_rate,
        expected_rate=p,
        lr_statistic=float(log_likelihood_ratio),
        p_value=float(p_value),
        significance_level=significance_level,
        reject_null=bool(reject_null),
        verdict=verdict,
    )


def classify_traffic_light(
    n_breaches: int,
    bands: list[TrafficLightBand] = TRAFFIC_LIGHT_BANDS,
) -> TrafficLightBand:
    """Classify a backtest's breach count into a Basel traffic-light zone.

    Note: the Basel bands are defined for a 250-day window at 99%
    confidence (expected breaches = 2.5). If the backtest window differs
    from 250 days or the confidence level differs from 99%, the bands are
    still applied as configured but the dashboard should display the
    EXPECTED breach count for context so the classification can be
    interpreted correctly.
    """
    for band in bands:
        if band.min_breaches <= n_breaches <= band.max_breaches:
            return band
    # Fallback: if breach count exceeds all defined bands, return the last
    # (most severe) band.
    return bands[-1]


def run_backtest(
    pnl: pd.Series,
    confidence: float,
    window: int = BACKTEST_WINDOW,
    significance_level: float = KUPIEC_SIGNIFICANCE,
) -> BacktestResult:
    """Run the full rolling-window backtest pipeline.

    Parameters
    ----------
    pnl : pd.Series
        Full historical daily portfolio P&L (INR), chronologically ordered.
    confidence : float
        VaR confidence level to backtest (e.g. 0.99).
    window : int
        Rolling lookback window (trading days).
    significance_level : float
        Significance level for the Kupiec test.

    Returns
    -------
    BacktestResult

    Raises
    ------
    ValueError
        If ``pnl`` has fewer than ``window + 1`` observations (no valid
        VaR estimates can be produced).
    """
    if len(pnl) < window + 1:
        raise ValueError(
            f"Need at least {window + 1} P&L observations to run a "
            f"{window}-day rolling backtest; got {len(pnl)}."
        )

    var_estimate = rolling_historical_var(pnl, confidence, window)

    # Restrict to the period where a VaR estimate is available.
    valid = var_estimate.notna()
    test_pnl = pnl[valid]
    test_var = var_estimate[valid]

    breaches = test_pnl < -test_var
    breaches.name = "breach"

    kupiec = kupiec_pof_test(
        n_observations=len(test_pnl),
        n_breaches=int(breaches.sum()),
        confidence=confidence,
        significance_level=significance_level,
    )
    traffic_light = classify_traffic_light(kupiec.n_breaches)

    return BacktestResult(
        pnl=test_pnl,
        var_estimate=test_var,
        breaches=breaches,
        confidence=confidence,
        kupiec=kupiec,
        traffic_light=traffic_light,
    )
