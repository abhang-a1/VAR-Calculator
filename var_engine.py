"""
var_engine.py
=============
Core Value-at-Risk (VaR) and Expected Shortfall (ES) computation engine.

This module implements three methodologies side-by-side, as requested by
the brief, so their assumptions and behaviour can be compared directly:

1. HISTORICAL SIMULATION (primary method)
2. PARAMETRIC / VARIANCE-COVARIANCE (delta-normal)
3. MONTE CARLO SIMULATION

All three are computed on the SAME portfolio P&L distribution definition
(see ``portfolio_pnl_series``) so that differences in reported VaR are
attributable to METHODOLOGY, not to inconsistent inputs.

Sign convention
----------------
Throughout this module, P&L and returns follow the usual finance
convention: a NEGATIVE number is a LOSS. VaR and ES are reported as
POSITIVE numbers representing the magnitude of a loss (i.e. "you could
lose up to ₹X"), which is the convention most readily understood by a risk
committee and matches typical regulatory reporting.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from config import (
    ES_CONFIDENCE_LEVEL,
    MONTE_CARLO_PATHS,
    RANDOM_SEED,
    SCALING_HORIZON_DAYS,
    VAR_CONFIDENCE_LEVELS,
)

EWMA_LAMBDA = 0.94


# ---------------------------------------------------------------------------
# Portfolio P&L construction
# ---------------------------------------------------------------------------

def portfolio_pnl_series(
    returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value_inr: float,
) -> pd.Series:
    """Build the historical daily portfolio P&L series.

    Methodology
    -----------
    This is "full revaluation, not parametric approximation" as required by
    the brief: for EACH historical day, we take the actual vector of asset
    log-returns observed that day, apply it to the CURRENT portfolio
    weights, and compute the resulting portfolio return and ₹ P&L. This
    means every row of the output represents "what would happen to TODAY's
    portfolio if tomorrow looked exactly like that historical day" - the
    defining idea of Historical Simulation.

    ``returns`` is the log-return matrix produced by ``data_loader``. For
    P&L we convert each asset move back to a simple return and revalue the
    current weighted portfolio:

        R_i,t = exp(r_i,t) - 1
        P&L_t = V * Σ_i w_i * R_i,t

    This is the correct full-revaluation calculation for a linear cash
    equity portfolio and avoids treating weighted log returns as exact P&L.

    Parameters
    ----------
    returns : pd.DataFrame
        Daily log returns, columns aligned to ``weights``.
    weights : np.ndarray
        Current portfolio weights (sum to 1.0).
    portfolio_value_inr : float
        Current total portfolio value in INR.

    Returns
    -------
    pd.Series
        Daily portfolio P&L in INR, indexed by date. A negative value is a
        loss.
    """
    simple_returns = np.expm1(returns.to_numpy())
    portfolio_returns = simple_returns @ weights
    pnl = pd.Series(
        portfolio_returns * portfolio_value_inr,
        index=returns.index,
        name="portfolio_pnl_inr",
    )
    return pnl


def portfolio_return_series(returns: pd.DataFrame, weights: np.ndarray) -> pd.Series:
    """Portfolio simple-return series for the current weighted book."""
    return pd.Series(
        np.expm1(returns.to_numpy()) @ weights,
        index=returns.index,
        name="portfolio_return",
    )


# ---------------------------------------------------------------------------
# Result containers
# ---------------------------------------------------------------------------

@dataclass
class VarResult:
    """Standardised VaR/ES result for a single methodology.

    All monetary figures are in INR. All "pct" figures are expressed as a
    POSITIVE fraction of portfolio value (e.g. 0.023 == 2.3% of portfolio
    value at risk).
    """

    method: str
    confidence: float
    var_1day_inr: float
    var_1day_pct: float
    var_10day_inr: float
    var_10day_pct: float
    es_inr: float | None = None
    es_pct: float | None = None
    es_confidence: float | None = None
    model_note: str | None = None


@dataclass
class RiskDiagnostics:
    """Desk-level diagnostics that explain the VaR number, not just quote it."""

    mean_daily_return: float
    annualized_volatility: float
    skewness: float
    excess_kurtosis: float
    worst_day: pd.Timestamp
    worst_day_pnl_inr: float
    best_day: pd.Timestamp
    best_day_pnl_inr: float
    max_drawdown_pct: float
    max_drawdown_start: pd.Timestamp
    max_drawdown_end: pd.Timestamp
    true_horizon_var_inr: float
    true_horizon_var_pct: float
    true_horizon_es_inr: float
    true_horizon_es_pct: float
    component_es: pd.DataFrame


def historical_horizon_var_es(
    returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value_inr: float,
    confidence: float,
    horizon_days: int = SCALING_HORIZON_DAYS,
) -> tuple[float, float]:
    """Compute true overlapping N-day historical VaR/ES from compounded returns.

    This is the empirical alternative to square-root-of-time scaling. It uses
    overlapping windows, so adjacent observations are not independent, but it
    directly measures realised N-day portfolio drawdowns in the sample.
    """
    portfolio_returns = portfolio_return_series(returns, weights)
    compounded = (1.0 + portfolio_returns).rolling(horizon_days).apply(np.prod, raw=True) - 1.0
    horizon_pnl = (compounded.dropna() * portfolio_value_inr).to_numpy()
    if len(horizon_pnl) == 0:
        return float("nan"), float("nan")

    alpha = 1 - confidence
    threshold = np.quantile(horizon_pnl, alpha)
    var_inr = -threshold
    tail = horizon_pnl[horizon_pnl <= threshold]
    es_inr = -tail.mean() if len(tail) else float("nan")
    return float(var_inr), float(es_inr)


def component_expected_shortfall(
    returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value_inr: float,
    confidence: float = ES_CONFIDENCE_LEVEL,
) -> pd.DataFrame:
    """Attribute historical ES to holdings by average tail-day contribution."""
    simple_returns = pd.DataFrame(
        np.expm1(returns.to_numpy()),
        index=returns.index,
        columns=returns.columns,
    )
    asset_pnl = simple_returns.mul(weights, axis=1) * portfolio_value_inr
    portfolio_pnl = asset_pnl.sum(axis=1)
    threshold = portfolio_pnl.quantile(1 - confidence)
    tail_asset_pnl = asset_pnl.loc[portfolio_pnl <= threshold]

    contributions = -tail_asset_pnl.mean()
    total_es = float(contributions.sum())
    contribution_pct = contributions / total_es if total_es != 0 else np.nan

    return (
        pd.DataFrame(
            {
                "Ticker": contributions.index,
                "ES Contribution (₹)": contributions.values,
                "Contribution (%)": contribution_pct.values,
            }
        )
        .sort_values("ES Contribution (₹)", ascending=False)
        .reset_index(drop=True)
    )


def risk_diagnostics(
    returns: pd.DataFrame,
    weights: np.ndarray,
    portfolio_value_inr: float,
    pnl: pd.Series,
    confidence: float = 0.99,
    horizon_days: int = SCALING_HORIZON_DAYS,
) -> RiskDiagnostics:
    """Compute distribution, drawdown and component-risk diagnostics."""
    portfolio_returns = portfolio_return_series(returns, weights)
    equity_curve = (1.0 + portfolio_returns).cumprod()
    running_peak = equity_curve.cummax()
    drawdowns = equity_curve / running_peak - 1.0
    max_drawdown_end = drawdowns.idxmin()
    max_drawdown_start = equity_curve.loc[:max_drawdown_end].idxmax()

    true_var, true_es = historical_horizon_var_es(
        returns, weights, portfolio_value_inr, confidence, horizon_days
    )

    return RiskDiagnostics(
        mean_daily_return=float(portfolio_returns.mean()),
        annualized_volatility=float(portfolio_returns.std(ddof=1) * np.sqrt(252)),
        skewness=float(stats.skew(portfolio_returns, bias=False)),
        excess_kurtosis=float(stats.kurtosis(portfolio_returns, fisher=True, bias=False)),
        worst_day=pnl.idxmin(),
        worst_day_pnl_inr=float(pnl.min()),
        best_day=pnl.idxmax(),
        best_day_pnl_inr=float(pnl.max()),
        max_drawdown_pct=float(drawdowns.min()),
        max_drawdown_start=max_drawdown_start,
        max_drawdown_end=max_drawdown_end,
        true_horizon_var_inr=true_var,
        true_horizon_var_pct=true_var / portfolio_value_inr,
        true_horizon_es_inr=true_es,
        true_horizon_es_pct=true_es / portfolio_value_inr,
        component_es=component_expected_shortfall(
            returns, weights, portfolio_value_inr, confidence=ES_CONFIDENCE_LEVEL
        ),
    )


# ---------------------------------------------------------------------------
# 1. Historical Simulation VaR / ES
# ---------------------------------------------------------------------------

def historical_var_es(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    es_confidence: float = ES_CONFIDENCE_LEVEL,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Historical Simulation VaR and Expected Shortfall.

    Methodology
    -----------
    - VaR at confidence level c (e.g. 95%) is defined as the loss that is
      exceeded with probability (1 - c). Equivalently, it is the
      ``(1-c)``-quantile of the P&L distribution, taken as a positive
      number.

      VaR_c = -Quantile_{1-c}(PnL)

      e.g. for 95% confidence, VaR_0.95 = -5th percentile of the P&L
      distribution.

    - This is computed by SORTING the empirical (historical) P&L
      observations and reading off the appropriate percentile - hence
      "Historical Simulation": we make NO assumption about the shape of
      the return distribution (no normality, no specific parametric form).
      Its only assumption is that the future will "look like" a resampling
      of the past (the historical window is an unweighted, equally-likely
      sample of future scenarios) - a limitation discussed in the
      Methodology tab.

    - Expected Shortfall (ES, also called CVaR) at confidence level c is
      the AVERAGE loss in the worst (1-c) fraction of outcomes - i.e. it
      answers "given that we are in the tail, how bad is it on average?"
      ES is a "coherent" risk measure (sub-additive, unlike VaR) and is the
      basis of the Basel III FRTB framework, which moved from 99% VaR to
      97.5% ES for internal-models capital calculations.

        ES_c = -E[ PnL | PnL <= Quantile_{1-c}(PnL) ]

    Parameters
    ----------
    pnl : pd.Series
        Historical daily portfolio P&L in INR (see
        ``portfolio_pnl_series``).
    portfolio_value_inr : float
        Current portfolio value, used to express VaR as a % of portfolio.
    confidence : float
        VaR confidence level, e.g. 0.95 or 0.99.
    es_confidence : float
        ES confidence level (Basel FRTB standard: 0.975).
    scaling_days : int
        Horizon (in days) for the scaled VaR figure (see
        ``scale_var_sqrt_time``).

    Returns
    -------
    VarResult
    """
    alpha = 1 - confidence
    var_1day_inr = -np.quantile(pnl.values, alpha)

    es_alpha = 1 - es_confidence
    es_threshold = np.quantile(pnl.values, es_alpha)
    tail_losses = pnl.values[pnl.values <= es_threshold]
    es_inr = -tail_losses.mean() if len(tail_losses) > 0 else np.nan

    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method="Historical Simulation",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr if not np.isnan(es_inr) else np.nan,
        es_confidence=es_confidence,
        model_note="Empirical unweighted scenarios; simple and transparent but slow to adapt to volatility regimes.",
    )


def ewma_volatility(series: pd.Series, decay: float = EWMA_LAMBDA) -> pd.Series:
    """RiskMetrics-style EWMA volatility estimate for a P&L or return series."""
    values = series.fillna(0.0).to_numpy(dtype=float)
    if len(values) == 0:
        return pd.Series(dtype=float, index=series.index, name="ewma_volatility")

    variance = np.empty_like(values)
    variance[0] = np.var(values, ddof=1) if len(values) > 1 else values[0] ** 2
    for i in range(1, len(values)):
        variance[i] = decay * variance[i - 1] + (1 - decay) * values[i - 1] ** 2

    return pd.Series(np.sqrt(np.maximum(variance, 0)), index=series.index, name="ewma_volatility")


def volatility_weighted_historical_var_es(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    es_confidence: float = ES_CONFIDENCE_LEVEL,
    decay: float = EWMA_LAMBDA,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Filtered / volatility-weighted Historical Simulation VaR.

    Each historical P&L observation is rescaled by current EWMA volatility
    divided by the EWMA volatility prevailing on that day. Calm historical
    periods are scaled up when today's volatility is higher; stressed periods
    are scaled down when today's volatility is lower. This is a pragmatic
    Hull-White / RiskMetrics-style upgrade over equal-weighted history.
    """
    vol = ewma_volatility(pnl, decay=decay).replace(0, np.nan).ffill().bfill()
    current_vol = float(vol.iloc[-1])
    scaled_pnl = pnl * (current_vol / vol)

    alpha = 1 - confidence
    var_1day_inr = -np.quantile(scaled_pnl.values, alpha)

    es_alpha = 1 - es_confidence
    es_threshold = np.quantile(scaled_pnl.values, es_alpha)
    tail_losses = scaled_pnl.values[scaled_pnl.values <= es_threshold]
    es_inr = -tail_losses.mean() if len(tail_losses) else np.nan
    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method=f"Volatility-Weighted Historical (EWMA {decay:.2f})",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr if not np.isnan(es_inr) else np.nan,
        es_confidence=es_confidence,
        model_note="EWMA-filtered history; reacts faster to volatility regime changes than plain historical simulation.",
    )


# ---------------------------------------------------------------------------
# Square-root-of-time scaling
# ---------------------------------------------------------------------------

def scale_var_sqrt_time(var_1day: float, horizon_days: int = SCALING_HORIZON_DAYS) -> float:
    """Scale a 1-day VaR to an N-day VaR using the square-root-of-time rule.

    VaR_N = VaR_1 * sqrt(N)

    Why this is used (regulatory convention)
    -----------------------------------------
    Basel market-risk capital rules require a 10-day holding period for VaR.
    Computing a TRUE 10-day Historical Simulation VaR would require either
    (a) 10-day overlapping return windows, which drastically reduces the
    number of independent observations available, or (b) far more history
    than is typically available. The square-root-of-time rule is a
    computationally convenient shortcut derived from the assumption that
    daily returns are i.i.d. (independent and identically distributed) with
    no autocorrelation: under i.i.d. returns, variance scales linearly with
    time, so standard deviation (and hence a quantile-based VaR for a fixed
    distribution shape) scales with sqrt(time).

    Why it is FLAWED
    ------------------
    - AUTOCORRELATION: Equity returns exhibit volatility clustering
      (GARCH-type effects) and sometimes short-term mean reversion or
      momentum. If returns are positively autocorrelated, multi-day losses
      compound faster than sqrt(N) would suggest (the rule UNDERSTATES
      risk); if negatively autocorrelated, it OVERSTATES risk.
    - FAT TAILS: sqrt(time) scaling implicitly assumes the SHAPE of the
      return distribution (and therefore the relationship between a 1-day
      quantile and a 10-day quantile) is preserved under aggregation. For
      fat-tailed (leptokurtic) distributions, extreme multi-day moves are
      more likely than a naive sqrt(10) scaling of a 1-day extreme
      percentile would imply.
    - REGIME CHANGES: A single bad day (e.g. a crash) does not necessarily
      mean the NEXT 9 days will each independently be "bad" in the same
      statistical sense - but it also doesn't mean they won't be WORSE
      (crises tend to cluster).

    In short: sqrt-of-time is used here because it is the regulatory
    standard and is simple/transparent, but the dashboard explicitly flags
    it as a simplifying convention, not a validated statistical result for
    this portfolio.

    Parameters
    ----------
    var_1day : float
        1-day VaR (in INR or as a percentage - the function is unit-agnostic).
    horizon_days : int
        Target horizon in trading days (default 10, per Basel).

    Returns
    -------
    float
        Scaled VaR in the same units as ``var_1day``.
    """
    return var_1day * np.sqrt(horizon_days)


# ---------------------------------------------------------------------------
# 2. Parametric (Variance-Covariance / Delta-Normal) VaR
# ---------------------------------------------------------------------------

def parametric_var(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Parametric (variance-covariance, "delta-normal") VaR.

    Methodology
    -----------
    Assumes portfolio P&L is NORMALLY distributed with mean ``mu`` and
    standard deviation ``sigma`` estimated from the historical sample.
    VaR is then the corresponding quantile of the Normal distribution:

        VaR_c = -(mu + sigma * z_{1-c})

    where ``z_{1-c}`` is the (1-c)-quantile of the standard Normal (a
    NEGATIVE number for c > 0.5, e.g. z_0.05 ≈ -1.645).

    When/why this UNDER- or OVER-estimates risk relative to Historical
    Simulation
    -----------------------------------------------------------------------
    - Equity return distributions are typically LEPTOKURTIC (fat-tailed)
      and often negatively skewed (large down-moves are more extreme/likely
      than large up-moves). The Normal distribution underestimates the
      probability of extreme moves in the tails.
    - As a result, Parametric VaR tends to UNDERSTATE risk at high
      confidence levels (e.g. 99%) for equity portfolios, especially during
      and after stress periods when realised kurtosis spikes.
    - Its main advantages are speed (closed-form, no resampling) and
      smoothness (small data changes produce small VaR changes, unlike
      Historical Simulation which can jump discretely as observations enter
      or leave the window).

    ES under the Normal assumption is also reported for comparison, using
    the closed-form Normal ES formula:

        ES_c = sigma * phi(z_{1-c}) / (1-c) - mu

    where phi is the standard Normal pdf.

    Parameters
    ----------
    pnl : pd.Series
        Historical daily portfolio P&L in INR.
    portfolio_value_inr : float
        Current portfolio value.
    confidence : float
        VaR confidence level.
    scaling_days : int
        Horizon for sqrt-time scaling.

    Returns
    -------
    VarResult
    """
    mu = pnl.mean()
    sigma = pnl.std(ddof=1)

    z = stats.norm.ppf(1 - confidence)
    var_1day_inr = -(mu + sigma * z)

    # Closed-form Normal Expected Shortfall at ES_CONFIDENCE_LEVEL.
    es_conf = ES_CONFIDENCE_LEVEL
    z_es = stats.norm.ppf(1 - es_conf)
    es_inr = sigma * stats.norm.pdf(z_es) / (1 - es_conf) - mu

    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method="Parametric (Variance-Covariance)",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr,
        es_confidence=es_conf,
        model_note="Normal delta approximation; fast, smooth, and usually too optimistic for equity tails.",
    )


def student_t_parametric_var(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Parametric VaR/ES from a fitted Student-t distribution."""
    df, loc, scale = stats.t.fit(pnl.values)
    df = max(float(df), 2.1)
    scale = float(scale)
    loc = float(loc)

    alpha = 1 - confidence
    z = stats.t.ppf(alpha, df)
    var_1day_inr = -(loc + scale * z)

    es_conf = ES_CONFIDENCE_LEVEL
    es_alpha = 1 - es_conf
    z_es = stats.t.ppf(es_alpha, df)
    tail_mean = loc - scale * (stats.t.pdf(z_es, df) * (df + z_es**2)) / ((df - 1) * es_alpha)
    es_inr = -tail_mean

    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method=f"Parametric Student-t (df={df:.1f})",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr,
        es_confidence=es_conf,
        model_note="Fat-tailed parametric model; captures tail thickness better than Normal but still assumes stable shape.",
    )


# ---------------------------------------------------------------------------
# 3. Monte Carlo VaR
# ---------------------------------------------------------------------------

def monte_carlo_var(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    n_paths: int = MONTE_CARLO_PATHS,
    random_seed: int = RANDOM_SEED,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Monte Carlo VaR via simulation from a fitted Normal distribution.

    Methodology
    -----------
    1. Fit a distribution to the historical portfolio P&L series. Here we
       fit a Normal distribution (mean ``mu``, std ``sigma``) - the same
       fitted parameters as the parametric method - for consistency and
       transparency. (A natural extension, noted in the README, is to fit
       a Student-t or skew-t distribution to better capture fat tails.)
    2. Draw ``n_paths`` (default 10,000) independent random samples from
       this fitted distribution, representing simulated 1-day portfolio
       P&L outcomes.
    3. VaR and ES are then computed EMPIRICALLY from the simulated sample,
       exactly as in Historical Simulation (sorted quantiles / tail
       averages) - but applied to SIMULATED rather than historically
       observed data.

    Why this differs from Historical Simulation and Parametric VaR
    -----------------------------------------------------------------
    - Because the simulated paths are drawn from a NORMAL distribution
      (same as the parametric method), Monte Carlo VaR here will converge
      to the Parametric VaR as ``n_paths -> infinity`` - the difference
      between the two is pure SAMPLING NOISE for a fixed seed/path count.
      This is intentional: it demonstrates that Monte Carlo is a
      SIMULATION TECHNIQUE, not a distributional assumption in itself - the
      risk estimate it produces is only as good as the distribution it
      simulates from. If the fitted distribution were instead a fat-tailed
      Student-t, GARCH-filtered, or bootstrapped-from-history distribution,
      Monte Carlo VaR could diverge meaningfully from both Historical
      Simulation and Normal-Parametric VaR.
    - Monte Carlo's practical advantage is flexibility: it can incorporate
      non-linear instruments (options), more complex multivariate
      distributions (copulas), and time-varying volatility (GARCH) far more
      naturally than the closed-form parametric approach - none of which
      are exploited in this simplified implementation, but the framework is
      extensible (see README "Limitations & Next Steps").

    Parameters
    ----------
    pnl : pd.Series
        Historical daily portfolio P&L in INR (used to fit mu, sigma).
    portfolio_value_inr : float
        Current portfolio value.
    confidence : float
        VaR confidence level.
    n_paths : int
        Number of simulated paths.
    random_seed : int
        Seed for reproducibility.
    scaling_days : int
        Horizon for sqrt-time scaling.

    Returns
    -------
    VarResult
    """
    mu = pnl.mean()
    sigma = pnl.std(ddof=1)

    rng = np.random.default_rng(random_seed)
    simulated_pnl = rng.normal(loc=mu, scale=sigma, size=n_paths)

    alpha = 1 - confidence
    var_1day_inr = -np.quantile(simulated_pnl, alpha)

    es_alpha = 1 - ES_CONFIDENCE_LEVEL
    es_threshold = np.quantile(simulated_pnl, es_alpha)
    tail_losses = simulated_pnl[simulated_pnl <= es_threshold]
    es_inr = -tail_losses.mean() if len(tail_losses) > 0 else np.nan

    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method="Monte Carlo Simulation",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr if not np.isnan(es_inr) else np.nan,
        es_confidence=ES_CONFIDENCE_LEVEL,
        model_note="Normal fitted Monte Carlo; useful as a simulation scaffold, not as a richer risk assumption.",
    )


def monte_carlo_student_t_var(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    n_paths: int = MONTE_CARLO_PATHS,
    random_seed: int = RANDOM_SEED,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Monte Carlo VaR from a fitted Student-t P&L distribution."""
    df, loc, scale = stats.t.fit(pnl.values)
    df = max(float(df), 2.1)
    rng = np.random.default_rng(random_seed + 17)
    simulated_pnl = stats.t.rvs(df, loc=loc, scale=scale, size=n_paths, random_state=rng)

    alpha = 1 - confidence
    var_1day_inr = -np.quantile(simulated_pnl, alpha)

    es_alpha = 1 - ES_CONFIDENCE_LEVEL
    es_threshold = np.quantile(simulated_pnl, es_alpha)
    tail_losses = simulated_pnl[simulated_pnl <= es_threshold]
    es_inr = -tail_losses.mean() if len(tail_losses) else np.nan
    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method=f"Monte Carlo Student-t (df={df:.1f})",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr if not np.isnan(es_inr) else np.nan,
        es_confidence=ES_CONFIDENCE_LEVEL,
        model_note="Fat-tailed Monte Carlo; preserves simulation flexibility while avoiding Normal-tail complacency.",
    )


def bootstrap_monte_carlo_var(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence: float,
    n_paths: int = MONTE_CARLO_PATHS,
    random_seed: int = RANDOM_SEED,
    scaling_days: int = SCALING_HORIZON_DAYS,
) -> VarResult:
    """Monte Carlo VaR by bootstrapping observed historical P&L scenarios."""
    rng = np.random.default_rng(random_seed + 31)
    simulated_pnl = rng.choice(pnl.to_numpy(), size=n_paths, replace=True)

    alpha = 1 - confidence
    var_1day_inr = -np.quantile(simulated_pnl, alpha)

    es_alpha = 1 - ES_CONFIDENCE_LEVEL
    es_threshold = np.quantile(simulated_pnl, es_alpha)
    tail_losses = simulated_pnl[simulated_pnl <= es_threshold]
    es_inr = -tail_losses.mean() if len(tail_losses) else np.nan
    var_10day_inr = scale_var_sqrt_time(var_1day_inr, scaling_days)

    return VarResult(
        method="Bootstrap Monte Carlo",
        confidence=confidence,
        var_1day_inr=var_1day_inr,
        var_1day_pct=var_1day_inr / portfolio_value_inr,
        var_10day_inr=var_10day_inr,
        var_10day_pct=var_10day_inr / portfolio_value_inr,
        es_inr=es_inr,
        es_pct=es_inr / portfolio_value_inr if not np.isnan(es_inr) else np.nan,
        es_confidence=ES_CONFIDENCE_LEVEL,
        model_note="Empirical scenario bootstrap; non-parametric, but cannot invent unseen crises.",
    )


# ---------------------------------------------------------------------------
# Convenience: run all methods for all confidence levels
# ---------------------------------------------------------------------------

def compute_all_var_methods(
    pnl: pd.Series,
    portfolio_value_inr: float,
    confidence_levels: list[float] = VAR_CONFIDENCE_LEVELS,
) -> pd.DataFrame:
    """Compute Historical, Parametric and Monte Carlo VaR/ES for each
    requested confidence level and return a tidy comparison table.

    Returns
    -------
    pd.DataFrame
        One row per (method, confidence) combination, with columns for
        1-day and 10-day VaR (₹ and %) and ES (₹ and %, at the configured
        ES confidence level).
    """
    rows = []
    for confidence in confidence_levels:
        for fn in (
            historical_var_es,
            volatility_weighted_historical_var_es,
            parametric_var,
            student_t_parametric_var,
            monte_carlo_var,
            monte_carlo_student_t_var,
            bootstrap_monte_carlo_var,
        ):
            result = fn(pnl, portfolio_value_inr, confidence)
            rows.append(
                {
                    "Method": result.method,
                    "VaR Confidence": f"{result.confidence:.0%}",
                    "1-Day VaR (₹)": result.var_1day_inr,
                    "1-Day VaR (%)": result.var_1day_pct,
                    "10-Day VaR (₹)": result.var_10day_inr,
                    "10-Day VaR (%)": result.var_10day_pct,
                    f"ES @ {result.es_confidence:.1%} (₹)": result.es_inr,
                    f"ES @ {result.es_confidence:.1%} (%)": result.es_pct,
                    "Model Note": result.model_note,
                }
            )
    return pd.DataFrame(rows)


def model_risk_summary(comparison_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise dispersion across models for each confidence level."""
    rows = []
    for confidence, group in comparison_df.groupby("VaR Confidence", sort=False):
        var_col = "1-Day VaR (₹)"
        es_cols = [c for c in group.columns if c.startswith("ES @") and c.endswith("(₹)")]
        es_col = es_cols[0] if es_cols else None
        rows.append(
            {
                "VaR Confidence": confidence,
                "Lowest 1-Day VaR (₹)": group[var_col].min(),
                "Highest 1-Day VaR (₹)": group[var_col].max(),
                "Model Spread (₹)": group[var_col].max() - group[var_col].min(),
                "Model Spread (%)": (group[var_col].max() - group[var_col].min()) / group[var_col].median(),
                "Highest VaR Method": group.loc[group[var_col].idxmax(), "Method"],
                "Highest ES (₹)": group[es_col].max() if es_col else np.nan,
            }
        )
    return pd.DataFrame(rows)
