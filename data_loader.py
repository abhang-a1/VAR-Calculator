"""
data_loader.py
===============
Data acquisition and preparation for the Portfolio VaR Calculator.

Methodology notes (for risk committee review)
-----------------------------------------------
1. SOURCE: We use Yahoo Finance (via the ``yfinance`` library) for daily
   adjusted-close prices on NSE-listed tickers (e.g. ``RELIANCE.NS``).
   Adjusted close is used (not raw close) so that dividends and splits do
   not appear as spurious return spikes/drops - this is essential for a
   clean return series.

2. RETURNS: We compute LOG returns, r_t = ln(P_t / P_{t-1}), rather than
   simple returns. Log returns are:
     - approximately additive over time (useful for multi-day scaling),
     - more symmetric for small price moves,
     - the conventional choice in market risk modelling.
   For the final P&L conversion we still convert back to simple terms
   where needed (see var_engine.py), since portfolio P&L is multiplicative
   in price relatives, not additive in log returns, for large moves. For
   daily VaR at typical equity volatilities the distinction is small, and
   using log returns throughout keeps the maths consistent and is the
   standard industry simplification.

3. NON-OVERLAPPING TRADING DAYS: Different NSE tickers can have isolated
   missing observations (e.g. a stock-specific trading halt, or a listing
   that started after our requested start date). Historical Simulation
   requires a SINGLE shared date index, because each row represents one
   "historical scenario" applied jointly to all positions. Our approach:

     a. Download each ticker's price series independently.
     b. Forward-fill isolated single-day gaps (e.g. data vendor glitches)
        up to a small limit - this avoids manufacturing large fake returns
        from a stale price, while not silently dropping a whole day for
        every ticker because one ticker had a one-day gap.
     c. INNER-JOIN (intersect) the date indices across all tickers, so the
        final return matrix only contains dates where EVERY ticker has a
        valid observation. This is the standard, conservative approach:
        it slightly shortens the effective history but guarantees that
        every row of the return matrix is a real, simultaneous market
        scenario (no look-ahead or fabricated co-movement).
     d. If the resulting overlap is below ``MIN_OBSERVATIONS``, we raise a
        clear error so the user can either drop the offending ticker or
        shorten the requested history.

4. CORPORATE ACTIONS: ``yfinance``'s "Adj Close" field already incorporates
   splits and dividends (Yahoo backward-adjusts the series), so no manual
   adjustment is required. We do NOT use raw "Close".

5. MISSING TICKERS / BAD INPUT: Any ticker that yfinance cannot resolve
   (typo, delisted, wrong suffix) is caught and reported back to the caller
   rather than silently dropped, so the user can fix their input.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
import yfinance as yf

from config import DEFAULT_HISTORY_PERIOD, MIN_OBSERVATIONS

logger = logging.getLogger(__name__)


class DataLoaderError(Exception):
    """Raised when portfolio price/return data cannot be assembled."""


@dataclass
class PortfolioData:
    """Container for the cleaned, aligned dataset used by downstream modules.

    Attributes
    ----------
    prices : pd.DataFrame
        Adjusted close prices, columns = tickers, index = trading dates
        (intersection across all tickers).
    returns : pd.DataFrame
        Daily log returns, same shape as ``prices`` minus the first row.
    tickers : list[str]
        Tickers successfully loaded, in the order they appear in ``prices``.
    weights : np.ndarray
        Portfolio weights aligned to ``tickers`` (sums to 1.0).
    portfolio_value_inr : float
        Total portfolio market value in INR, used to convert % VaR to ₹.
    warnings : list[str]
        Human-readable notes about data quality decisions made during
        loading (dropped tickers, forward-fills applied, overlap shortened,
        etc.) - surfaced in the dashboard for transparency.
    """

    prices: pd.DataFrame
    returns: pd.DataFrame
    tickers: list[str]
    weights: np.ndarray
    portfolio_value_inr: float
    warnings: list[str]


def _download_prices(ticker: str, period: str) -> pd.Series | None:
    """Download adjusted-close prices for a single ticker.

    Returns ``None`` (rather than raising) if the ticker cannot be
    resolved or returns no data, so the caller can decide how to handle
    a single bad ticker without aborting the whole portfolio load.
    """
    try:
        data = yf.download(
            ticker,
            period=period,
            auto_adjust=True,  # "Close" becomes split/dividend-adjusted
            progress=False,
        )
    except Exception as exc:  # pragma: no cover - network/library errors
        logger.warning("Download failed for %s: %s", ticker, exc)
        return None

    if data is None or data.empty:
        return None

    # yfinance >=0.2 sometimes returns MultiIndex columns even for a single
    # ticker. Normalise to a flat Series of close prices.
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            close = data["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
        else:
            return None
    else:
        if "Close" not in data.columns:
            return None
        close = data["Close"]

    close = close.dropna()
    if close.empty:
        return None

    close.name = ticker
    return close


def load_portfolio_data(
    tickers: list[str],
    weights: list[float] | np.ndarray,
    portfolio_value_inr: float,
    period: str = DEFAULT_HISTORY_PERIOD,
    ffill_limit: int = 2,
) -> PortfolioData:
    """Fetch, clean, align and return portfolio price/return data.

    Parameters
    ----------
    tickers : list[str]
        NSE tickers in Yahoo Finance format, e.g. ``["RELIANCE.NS", ...]``.
    weights : list[float] | np.ndarray
        Portfolio weights corresponding to ``tickers``. Will be
        renormalised to sum to 1.0 (so callers may pass raw quantities *
        prices, or already-normalised weights).
    portfolio_value_inr : float
        Total current market value of the portfolio in INR.
    period : str
        yfinance period string (e.g. "2y", "5y") controlling how much
        history is requested.
    ffill_limit : int
        Maximum number of consecutive missing days to forward-fill per
        ticker before relying on the cross-ticker intersection. A small
        limit (default 2) handles isolated data-vendor gaps without
        masking genuine multi-day trading halts.

    Returns
    -------
    PortfolioData

    Raises
    ------
    DataLoaderError
        If no tickers can be loaded, or if the overlapping history across
        all loaded tickers is shorter than ``MIN_OBSERVATIONS``.
    """
    if len(tickers) != len(weights):
        raise DataLoaderError(
            f"Number of tickers ({len(tickers)}) must match number of "
            f"weights ({len(weights)})."
        )
    if portfolio_value_inr <= 0:
        raise DataLoaderError("Portfolio value must be positive.")

    warnings: list[str] = []
    series_list: list[pd.Series] = []
    good_tickers: list[str] = []
    good_weights: list[float] = []

    for ticker, weight in zip(tickers, weights):
        series = _download_prices(ticker, period)
        if series is None:
            warnings.append(
                f"'{ticker}' could not be loaded (bad ticker, delisted, "
                f"or no data for the requested period) - excluded from "
                f"the portfolio."
            )
            continue

        # Forward-fill small isolated gaps within this ticker's own series.
        n_missing_before = series.isna().sum()
        series = series.ffill(limit=ffill_limit)
        n_missing_after = series.isna().sum()
        n_filled = n_missing_before - n_missing_after
        if n_filled > 0:
            warnings.append(
                f"'{ticker}': forward-filled {n_filled} isolated missing "
                f"price observation(s) (limit={ffill_limit})."
            )
        series = series.dropna()

        series_list.append(series)
        good_tickers.append(ticker)
        good_weights.append(weight)

    if not series_list:
        raise DataLoaderError(
            "None of the requested tickers could be loaded. Check ticker "
            "symbols (NSE tickers need a '.NS' suffix, e.g. 'RELIANCE.NS')."
        )

    # Inner-join on the date index: only keep dates where ALL tickers traded.
    prices = pd.concat(series_list, axis=1, join="inner")
    prices = prices.sort_index()

    if len(prices) < MIN_OBSERVATIONS:
        raise DataLoaderError(
            f"Only {len(prices)} overlapping trading days found across "
            f"{good_tickers}. At least {MIN_OBSERVATIONS} are required for "
            f"a reliable historical simulation. Try removing recently "
            f"listed tickers or requesting a longer history period."
        )

    # Renormalise weights to sum to 1 (in case any tickers were dropped, or
    # the caller passed raw monetary allocations rather than weights).
    weights_arr = np.asarray(good_weights, dtype=float)
    if weights_arr.sum() <= 0:
        raise DataLoaderError("Portfolio weights must sum to a positive number.")
    weights_arr = weights_arr / weights_arr.sum()

    # Log returns: r_t = ln(P_t / P_{t-1})
    returns = np.log(prices / prices.shift(1)).dropna(how="any")

    if len(returns) < MIN_OBSERVATIONS:
        raise DataLoaderError(
            f"Only {len(returns)} overlapping daily returns available "
            f"(minimum {MIN_OBSERVATIONS}). Try a longer history period."
        )

    n_dropped = (len(prices) - 1) - len(returns)
    if n_dropped > 0:
        warnings.append(
            f"{n_dropped} additional row(s) dropped from the return matrix "
            f"due to residual gaps after alignment."
        )

    return PortfolioData(
        prices=prices,
        returns=returns,
        tickers=good_tickers,
        weights=weights_arr,
        portfolio_value_inr=portfolio_value_inr,
        warnings=warnings,
    )


def load_benchmark_returns(benchmark_ticker: str, period: str = DEFAULT_HISTORY_PERIOD) -> pd.Series:
    """Load daily log returns for a benchmark index (e.g. NIFTY 50).

    Used for beta estimation in the hypothetical-shock stress tests.
    Raises ``DataLoaderError`` if the benchmark cannot be loaded.
    """
    series = _download_prices(benchmark_ticker, period)
    if series is None:
        raise DataLoaderError(
            f"Could not load benchmark '{benchmark_ticker}' - beta-adjusted "
            f"shock scenarios will be unavailable."
        )
    returns = np.log(series / series.shift(1)).dropna()
    returns.name = benchmark_ticker
    return returns
