"""
config.py
=========
Centralised configuration and constants for the Portfolio VaR Calculator.

Rationale (for risk committee review)
--------------------------------------
All "magic numbers" used across the engine (confidence levels, lookback
windows, scaling horizons, crisis windows, Basel traffic-light bands, etc.)
are defined here ONCE. This:

1. Makes assumptions auditable - a reviewer can see every parameter choice
   in a single file rather than hunting through code.
2. Ensures consistency - the same confidence level / lookback is used by
   the VaR engine, the backtester and the dashboard.
3. Makes sensitivity analysis trivial - change a constant here and re-run
   to see how results move (this is itself a useful exercise to show a
   risk committee, since historical simulation results are well known to
   be lookback-window dependent).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


# ---------------------------------------------------------------------------
# Data / universe defaults
# ---------------------------------------------------------------------------

# Default NSE universe. ".NS" suffix is required by yfinance for NSE-listed
# securities (Yahoo Finance convention). Users can override this list in the
# Streamlit sidebar.
DEFAULT_TICKERS: list[str] = [
    "RELIANCE.NS",
    "HDFCBANK.NS",
    "INFY.NS",
    "TCS.NS",
    "ICICIBANK.NS",
]

# Benchmark used for beta estimation and hypothetical shock scenarios.
# ^NSEI is the Yahoo Finance symbol for the NIFTY 50 index.
BENCHMARK_TICKER: str = "^NSEI"

# Default lookback period for historical price data. 2-5 years is the range
# requested; we default to the upper end (5y) because longer histories give
# Historical Simulation more tail observations to draw on, at the cost of
# embedding less "current" volatility regimes. This trade-off is discussed
# explicitly in the Methodology tab.
DEFAULT_HISTORY_PERIOD: str = "5y"

# Minimum number of overlapping daily observations required across the
# portfolio before we consider the dataset usable for VaR estimation.
# 250 trading days ~= 1 calendar year, the Basel minimum sample size for
# market risk internal models.
MIN_OBSERVATIONS: int = 250


# ---------------------------------------------------------------------------
# VaR / ES parameters
# ---------------------------------------------------------------------------

# Confidence levels required by the brief. Stored as the "alpha" (tail
# probability), i.e. 0.05 -> 95% VaR, 0.01 -> 99% VaR.
VAR_CONFIDENCE_LEVELS: list[float] = [0.95, 0.99]

# Expected Shortfall confidence level. FRTB (Fundamental Review of the
# Trading Book, Basel III) replaced 99% VaR with 97.5% Expected Shortfall
# because, for normally distributed P&L, ES at 97.5% is approximately
# calibration-equivalent to VaR at 99% in terms of capital, while ES also
# captures the SEVERITY of tail losses beyond the threshold (VaR does not).
ES_CONFIDENCE_LEVEL: float = 0.975

# Base horizon for Historical Simulation: 1 trading day. This is the natural
# horizon because each historical observation IS a 1-day return.
BASE_HORIZON_DAYS: int = 1

# Regulatory scaling horizon (Basel Pillar 1 market risk capital uses a
# 10-day holding period). VaR_10day = VaR_1day * sqrt(10) is the
# "square-root-of-time" rule - see var_engine.py for the full discussion of
# why this is a convention, not a statistically validated result, for
# portfolios with autocorrelated or fat-tailed returns.
SCALING_HORIZON_DAYS: int = 10


# ---------------------------------------------------------------------------
# Monte Carlo parameters
# ---------------------------------------------------------------------------

# Number of simulated paths for Monte Carlo VaR. 10,000 is a common
# pedagogical / desk-level choice: large enough that the 1st/5th percentile
# estimates are reasonably stable (standard error of a quantile estimate
# shrinks with sqrt(N)), small enough to run interactively in a dashboard.
MONTE_CARLO_PATHS: int = 10_000

# Fixed random seed for reproducibility. A risk model whose outputs change
# every time it is re-run (for the SAME input data) is very hard to validate
# and audit - so we fix the seed by default. The dashboard can expose this
# as an "advanced" toggle if needed.
RANDOM_SEED: int = 42


# ---------------------------------------------------------------------------
# Backtesting parameters
# ---------------------------------------------------------------------------

# Rolling window length used to ESTIMATE VaR at each point in the backtest.
# 250 trading days (~1 year) is the standard regulatory lookback for
# internal-models-approach VaR backtesting.
BACKTEST_WINDOW: int = 250

# Kupiec POF (Proportion of Failures) test significance level. A p-value
# below this threshold leads to REJECTING the null hypothesis that the
# model's breach rate matches the stated confidence level.
KUPIEC_SIGNIFICANCE: float = 0.05


@dataclass(frozen=True)
class TrafficLightBand:
    """A single Basel traffic-light zone for VaR backtesting.

    The Basel Committee's traffic-light approach (Basel Committee on Banking
    Supervision, 1996, "Supervisory framework for the use of backtesting in
    conjunction with the internal models approach") classifies the number of
    VaR exceptions over a 250-day window into three zones, each implying a
    different supervisory response (and capital multiplier add-on).
    """

    name: str
    min_breaches: int
    max_breaches: int  # inclusive; use a large number for "and above"
    multiplier_addon: float
    description: str


# Basel traffic-light zones for a 250-day window at 99% VaR. Expected number
# of breaches under a correctly calibrated 99% model over 250 days is 2.5.
TRAFFIC_LIGHT_BANDS: list[TrafficLightBand] = [
    TrafficLightBand(
        name="Green",
        min_breaches=0,
        max_breaches=4,
        multiplier_addon=0.00,
        description=(
            "0-4 exceptions: model performance consistent with a "
            "99% confidence model. No supervisory action."
        ),
    ),
    TrafficLightBand(
        name="Yellow",
        min_breaches=5,
        max_breaches=9,
        multiplier_addon=0.40,  # Basel adds 0.40 to 0.85 in steps of 0.05
        description=(
            "5-9 exceptions: model may be inaccurate; increased scrutiny "
            "and a possible capital multiplier add-on (0.40-0.85)."
        ),
    ),
    TrafficLightBand(
        name="Red",
        min_breaches=10,
        max_breaches=250,
        multiplier_addon=1.00,
        description=(
            "10+ exceptions: strong evidence the model underestimates "
            "risk. Maximum capital multiplier add-on and mandatory review."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Stress testing - historical crisis windows
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CrisisWindow:
    """A named historical date range used for stress-test replay."""

    name: str
    start: date
    end: date
    description: str


# NOTE on the "2008 GFC proxy": Yahoo Finance NSE data for many current
# large-cap tickers (e.g. HDFC Bank, Infosys) IS available back to 2008, but
# data quality / corporate-action adjustments for that era are less reliable
# and some tickers may not have listed yet. We therefore treat 2008 as a
# "proxy" window: the engine will use whatever overlapping data exists for
# the user's chosen tickers and will clearly flag if a ticker has
# insufficient history for this window, rather than silently dropping it.
CRISIS_WINDOWS: list[CrisisWindow] = [
    CrisisWindow(
        name="Global Financial Crisis (2008)",
        start=date(2008, 9, 1),
        end=date(2008, 12, 31),
        description=(
            "Lehman Brothers collapse and aftermath. Global equity markets, "
            "including NIFTY, fell ~50-60% peak-to-trough over 2008. Used "
            "as a 'proxy' window - data availability for individual NSE "
            "tickers this far back varies and is flagged accordingly."
        ),
    ),
    CrisisWindow(
        name="IL&FS / NBFC Crisis (2018)",
        start=date(2018, 8, 1),
        end=date(2018, 10, 31),
        description=(
            "IL&FS default triggered a liquidity crisis across Indian "
            "non-bank financial companies (NBFCs), with sharp sell-offs "
            "in financial-sector stocks and broad market contagion."
        ),
    ),
    CrisisWindow(
        name="COVID-19 Crash (2020)",
        start=date(2020, 2, 1),
        end=date(2020, 3, 31),
        description=(
            "Global pandemic shock. NIFTY 50 fell ~38% from its February "
            "2020 peak to the March 2020 trough in roughly five weeks - "
            "one of the fastest drawdowns in NSE history."
        ),
    ),
]


# ---------------------------------------------------------------------------
# Hypothetical shock scenarios
# ---------------------------------------------------------------------------

# Simple hypothetical NIFTY index shocks (as decimal returns, e.g. -0.05 = -5%)
# used for beta-adjusted what-if analysis: portfolio_shock = beta * index_shock.
HYPOTHETICAL_NIFTY_SHOCKS: list[float] = [-0.05, -0.10]


# ---------------------------------------------------------------------------
# Display / formatting
# ---------------------------------------------------------------------------

CURRENCY_SYMBOL: str = "₹"  # INR symbol
TRADING_DAYS_PER_YEAR: int = 252
