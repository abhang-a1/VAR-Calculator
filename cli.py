"""
cli.py
======
Terminal (command-line) interface for the Portfolio VaR Calculator.

This provides the same analysis as the Streamlit dashboard (app.py) -
Historical Simulation / Parametric / Monte Carlo VaR & ES, sqrt-of-time
scaling, rolling backtest with Kupiec POF test and Basel traffic-light
classification, and crisis/hypothetical stress testing - as a plain-text
report printed to stdout, PLUS a self-contained HTML dashboard (charts +
tables, built with Plotly) that can be opened in any browser.

No demo / placeholder portfolio is used. Run with no arguments and you will
be prompted interactively for your own tickers, weights, portfolio value
and settings. Alternatively, pass everything via command-line flags for
non-interactive / scripted use.

Usage
-----
    python cli.py                       # interactive prompts
    python cli.py --tickers RELIANCE.NS TCS.NS INFY.NS --weights 40 30 30 \\
        --value 5000000 --period 5y

Run `python cli.py --help` for all options.
"""

from __future__ import annotations

import argparse
import os
import sys
import textwrap

import numpy as np
import pandas as pd

from backtester import run_backtest
from config import (
    BACKTEST_WINDOW,
    BENCHMARK_TICKER,
    CURRENCY_SYMBOL,
    DEFAULT_HISTORY_PERIOD,
    ES_CONFIDENCE_LEVEL,
    SCALING_HORIZON_DAYS,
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


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def fmt_inr(value: float) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{CURRENCY_SYMBOL}{value:,.0f}"


def fmt_pct(value: float, decimals: int = 2) -> str:
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def section(title: str) -> None:
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


def subsection(title: str) -> None:
    print()
    print("-" * 78)
    print(title)
    print("-" * 78)


# ---------------------------------------------------------------------------
# Interactive prompts (no demo data — every run uses the user's own inputs)
# ---------------------------------------------------------------------------

def prompt_for_inputs() -> argparse.Namespace:
    """Interactively collect portfolio details from the user.

    Used whenever the script is launched with no command-line arguments.
    There is no built-in "sample" portfolio — the user must supply at
    least one ticker.
    """
    print("=== Portfolio VaR Calculator — Interactive Setup ===")
    print("(Tip: pass --tickers/--weights/etc. as command-line flags to skip these prompts.)\n")

    tickers: list[str] = []
    while not tickers:
        raw = input(
            "Enter NSE tickers, comma-separated (Yahoo Finance format, "
            "e.g. RELIANCE.NS, TCS.NS, INFY.NS): "
        ).strip()
        tickers = [t.strip().upper() for t in raw.split(",") if t.strip()]
        if not tickers:
            print("  Please enter at least one ticker.\n")

    weights: list[float] | None = None
    raw_w = input(
        f"Enter weights for these {len(tickers)} ticker(s), comma-separated "
        f"(any positive numbers — they'll be renormalised; leave blank for equal weights): "
    ).strip()
    if raw_w:
        try:
            parsed = [float(w.strip()) for w in raw_w.split(",")]
            if len(parsed) != len(tickers):
                print(
                    f"  Got {len(parsed)} weight(s) for {len(tickers)} ticker(s) — "
                    f"using equal weights instead."
                )
            else:
                weights = parsed
        except ValueError:
            print("  Could not parse weights — using equal weights instead.")

    raw_v = input("Total portfolio value in INR (default 10,000,000): ").strip()
    try:
        value = float(raw_v.replace(",", "")) if raw_v else 10_000_000.0
    except ValueError:
        print("  Could not parse value — using default of ₹10,000,000.")
        value = 10_000_000.0

    raw_p = input("Price history period — 2y, 3y or 5y (default 5y): ").strip().lower()
    period = raw_p if raw_p in ("2y", "3y", "5y") else DEFAULT_HISTORY_PERIOD

    raw_bw = input(f"Backtest rolling window in trading days (default {BACKTEST_WINDOW}): ").strip()
    try:
        backtest_window = int(raw_bw) if raw_bw else BACKTEST_WINDOW
    except ValueError:
        backtest_window = BACKTEST_WINDOW

    raw_bc = input("Backtest VaR confidence level — 0.95 or 0.99 (default 0.99): ").strip()
    try:
        backtest_confidence = float(raw_bc) if raw_bc else 0.99
        if backtest_confidence not in VAR_CONFIDENCE_LEVELS:
            print(f"  {backtest_confidence} is not a supported confidence level — using 0.99.")
            backtest_confidence = 0.99
    except ValueError:
        backtest_confidence = 0.99

    raw_outdir = input(
        "Folder to save reports in (default: current directory): "
    ).strip()
    outdir = raw_outdir or "."

    raw_format = input("Create dashboard as HTML, Excel, or both? (default: both): ").strip().lower()
    if raw_format not in ("html", "excel", "both"):
        raw_format = "both"

    return argparse.Namespace(
        tickers=tickers,
        weights=weights,
        value=value,
        period=period,
        backtest_window=backtest_window,
        backtest_confidence=backtest_confidence,
        report_format=raw_format,
        outdir=outdir,
    )


# ---------------------------------------------------------------------------
# Argument parsing (non-interactive / scripted use)
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Portfolio Value at Risk (VaR) Calculator - NSE Equities (terminal report + HTML dashboard).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent(
            """\
            Examples:
              python cli.py
                  (interactive — prompts you for tickers, weights, etc.)

              python cli.py --tickers RELIANCE.NS TCS.NS INFY.NS --weights 50 30 20
              python cli.py --tickers HDFCBANK.NS ICICIBANK.NS --value 2500000 \\
                  --period 3y --backtest-confidence 0.95 --outdir reports/
            """
        ),
    )
    parser.add_argument(
        "--tickers", nargs="+", default=None,
        help="NSE tickers in Yahoo Finance format (e.g. RELIANCE.NS HDFCBANK.NS). "
             "Required for non-interactive use — there is no default/demo portfolio.",
    )
    parser.add_argument(
        "--weights", nargs="+", type=float, default=None,
        help="Portfolio weights (any positive numbers, renormalised to sum to 1). "
             "Must match number of --tickers. Default: equal weights.",
    )
    parser.add_argument(
        "--value", type=float, default=10_000_000.0,
        help="Total portfolio value in INR (default: 10,000,000).",
    )
    parser.add_argument(
        "--period", default=DEFAULT_HISTORY_PERIOD, choices=["2y", "3y", "5y"],
        help=f"Price history period (default: {DEFAULT_HISTORY_PERIOD}).",
    )
    parser.add_argument(
        "--backtest-window", type=int, default=BACKTEST_WINDOW,
        help=f"Rolling backtest window in trading days (default: {BACKTEST_WINDOW}).",
    )
    parser.add_argument(
        "--backtest-confidence", type=float, default=0.99,
        choices=VAR_CONFIDENCE_LEVELS,
        help="VaR confidence level to backtest (default: 0.99).",
    )
    parser.add_argument(
        "--no-dashboard", action="store_true",
        help="Skip report file generation (terminal report only).",
    )
    parser.add_argument(
        "--report-format",
        choices=["html", "excel", "both"],
        default="both",
        help="Report file output format: HTML dashboard, Excel workbook, or both (default: both).",
    )
    parser.add_argument(
        "--outdir", default=".",
        help="Directory to save generated report files in (default: current directory).",
    )
    args = parser.parse_args(argv)
    if args.no_dashboard:
        args.report_format = "none"
    return args


# ---------------------------------------------------------------------------
# Main report
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv[1:] if argv is None else argv

    if not raw_argv:
        args = prompt_for_inputs()
    else:
        args = parse_args(raw_argv)
        if not args.tickers:
            print(
                "ERROR: --tickers is required (or run `python cli.py` with no "
                "arguments for interactive setup).",
                file=sys.stderr,
            )
            return 1

    tickers = [t.strip().upper() for t in args.tickers]
    if args.weights is None:
        weights = [1.0] * len(tickers)
    else:
        if len(args.weights) != len(tickers):
            print(
                f"ERROR: {len(tickers)} tickers but {len(args.weights)} weights "
                f"provided. They must match.",
                file=sys.stderr,
            )
            return 1
        weights = args.weights

    section("PORTFOLIO VALUE AT RISK CALCULATOR — NSE EQUITIES")
    print(f"Tickers requested : {', '.join(tickers)}")
    print(f"Portfolio value   : {fmt_inr(args.value)}")
    print(f"History period    : {args.period}")

    # -- Load data -----------------------------------------------------------
    try:
        pdata = load_portfolio_data(
            tickers=tickers, weights=weights, portfolio_value_inr=args.value, period=args.period
        )
    except DataLoaderError as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Tickers loaded    : {', '.join(pdata.tickers)}")
    weights_pct = ", ".join(f"{t}={w:.1%}" for t, w in zip(pdata.tickers, pdata.weights))
    print(f"Weights           : {weights_pct}")
    print(
        f"History           : {len(pdata.returns):,} trading days "
        f"({pdata.returns.index[0].date()} to {pdata.returns.index[-1].date()})"
    )

    if pdata.warnings:
        subsection("Data Quality Notes")
        for w in pdata.warnings:
            print(f"  - {w}")

    pnl = portfolio_pnl_series(pdata.returns, pdata.weights, pdata.portfolio_value_inr)
    diagnostics = risk_diagnostics(
        pdata.returns,
        pdata.weights,
        pdata.portfolio_value_inr,
        pnl,
        confidence=VAR_CONFIDENCE_LEVELS[-1],
    )

    # -- VaR / ES summary ------------------------------------------------------
    section("1. VALUE AT RISK & EXPECTED SHORTFALL — HISTORICAL SIMULATION")

    hist_results = {}
    for conf in VAR_CONFIDENCE_LEVELS:
        result = historical_var_es(pnl, pdata.portfolio_value_inr, conf)
        hist_results[conf] = result
        print(f"\n  Confidence level: {conf:.0%}")
        print(f"    1-Day  VaR : {fmt_inr(result.var_1day_inr):>15}   ({fmt_pct(result.var_1day_pct)} of portfolio)")
        print(f"    {SCALING_HORIZON_DAYS}-Day VaR : {fmt_inr(result.var_10day_inr):>15}   ({fmt_pct(result.var_10day_pct)} of portfolio)  [sqrt-time scaled]")

    es_result = hist_results[VAR_CONFIDENCE_LEVELS[-1]]
    print(f"\n  Expected Shortfall (ES) @ {ES_CONFIDENCE_LEVEL:.1%} (Basel III FRTB standard):")
    print(f"    ES         : {fmt_inr(es_result.es_inr):>15}   ({fmt_pct(es_result.es_pct)} of portfolio)")

    print(
        "\n  NOTE ON SQRT-OF-TIME SCALING: the "
        f"{SCALING_HORIZON_DAYS}-day figures above are derived as "
        f"`1-day VaR x sqrt({SCALING_HORIZON_DAYS})`, the Basel regulatory "
        "convention for scaling a 1-day VaR to a 10-day holding period. "
        "This assumes i.i.d. daily returns and is known to be IMPERFECT "
        "for equities: returns exhibit AUTOCORRELATION (volatility "
        "clustering / momentum / mean reversion), and FAT TAILS mean "
        "extreme multi-day losses can be disproportionately worse than a "
        "simple sqrt-time scaling implies. See section 5 (Methodology)."
    )

    # -- Method comparison -------------------------------------------------
    section("2. METHOD COMPARISON: HISTORICAL vs. PARAMETRIC vs. MONTE CARLO")

    comparison_df = compute_all_var_methods(pnl, pdata.portfolio_value_inr, VAR_CONFIDENCE_LEVELS)
    model_risk_df = model_risk_summary(comparison_df)
    display_df = comparison_df.copy()
    for col in display_df.columns:
        if col.endswith("(₹)"):
            display_df[col] = display_df[col].map(fmt_inr)
        elif col.endswith("(%)"):
            display_df[col] = display_df[col].map(fmt_pct)
    print()
    print(display_df.to_string(index=False))

    subsection("Model Risk / Dispersion")
    model_risk_display = model_risk_df.copy()
    for col in model_risk_display.columns:
        if col.endswith("(₹)"):
            model_risk_display[col] = model_risk_display[col].map(fmt_inr)
        elif col.endswith("(%)"):
            model_risk_display[col] = model_risk_display[col].map(fmt_pct)
    print(model_risk_display.to_string(index=False))

    print(
        textwrap.dedent(
            """
            How to read this table — when each method over/underestimates risk:
              - Historical Simulation makes no distributional assumption; its
                accuracy depends on whether the lookback window contains a
                representative sample of future tail events.
              - Parametric (Variance-Covariance) assumes Normally distributed
                returns. Equity returns are typically fat-tailed and
                negatively skewed, so this method tends to UNDERESTIMATE tail
                risk at high confidence levels relative to Historical
                Simulation.
              - Monte Carlo (Normal-fitted) simulates from the same Normal
                distribution as the Parametric method, so it converges to the
                same answer with enough paths - differences here reflect
                sampling noise, not a different risk view.
            """
        )
    )

    # -- Risk diagnostics ---------------------------------------------------
    section("3. RISK DIAGNOSTICS")
    print(f"\n  Annualized volatility       : {fmt_pct(diagnostics.annualized_volatility)}")
    print(f"  Daily mean return           : {fmt_pct(diagnostics.mean_daily_return, 3)}")
    print(f"  Daily skewness              : {diagnostics.skewness:.3f}")
    print(f"  Excess kurtosis             : {diagnostics.excess_kurtosis:.3f}")
    print(
        f"  Worst day                   : {diagnostics.worst_day.date()} "
        f"({fmt_inr(diagnostics.worst_day_pnl_inr)})"
    )
    print(
        f"  Best day                    : {diagnostics.best_day.date()} "
        f"({fmt_inr(diagnostics.best_day_pnl_inr)})"
    )
    print(
        f"  Max drawdown                : {fmt_pct(diagnostics.max_drawdown_pct)} "
        f"({diagnostics.max_drawdown_start.date()} to {diagnostics.max_drawdown_end.date()})"
    )
    print(
        f"  True {SCALING_HORIZON_DAYS}-day historical VaR @ 99% : "
        f"{fmt_inr(diagnostics.true_horizon_var_inr)} "
        f"({fmt_pct(diagnostics.true_horizon_var_pct)})"
    )
    print(
        f"  True {SCALING_HORIZON_DAYS}-day historical ES @ 99%  : "
        f"{fmt_inr(diagnostics.true_horizon_es_inr)} "
        f"({fmt_pct(diagnostics.true_horizon_es_pct)})"
    )

    subsection("Component Expected Shortfall @ 97.5%")
    component_display = diagnostics.component_es.copy()
    component_display["ES Contribution (₹)"] = component_display["ES Contribution (₹)"].map(fmt_inr)
    component_display["Contribution (%)"] = component_display["Contribution (%)"].map(fmt_pct)
    print(component_display.to_string(index=False))

    # -- Backtesting ----------------------------------------------------------
    section("4. BACKTESTING")

    try:
        bt = run_backtest(pnl, confidence=args.backtest_confidence, window=args.backtest_window)
    except ValueError as exc:
        print(f"\n  Could not run backtest: {exc}")
        bt = None

    if bt is not None:
        k = bt.kupiec
        tl = bt.traffic_light

        print(f"\n  Confidence level backtested : {bt.confidence:.0%}")
        print(f"  Rolling window               : {args.backtest_window} trading days")
        print(f"  Observations tested          : {k.n_observations:,}")
        print(f"  Breaches (exceptions)        : {k.n_breaches}")
        print(f"  Expected breaches            : {k.expected_breaches:.2f}")
        print(f"  Observed breach rate         : {k.breach_rate:.2%}  (expected: {k.expected_rate:.2%})")

        print(f"\n  Basel traffic-light zone: {tl.name}")
        print(f"    {tl.description}")
        if tl.multiplier_addon > 0:
            print(f"    Indicative capital multiplier add-on: +{tl.multiplier_addon:.2f}")

        print("\n  Kupiec Proportion-of-Failures (POF) test:")
        print(f"    LR statistic       : {k.lr_statistic:.4f}")
        print(f"    p-value            : {k.p_value:.4f}")
        print(f"    Significance level : {k.significance_level:.0%}")
        print(f"    Verdict            : {k.verdict}")

    # -- Stress testing ---------------------------------------------------------
    section("5. STRESS TESTING")

    subsection("5a. Historical Crisis Scenario Replay")
    scenario_results = replay_historical_scenarios(pdata.returns, pdata.weights, pdata.portfolio_value_inr)
    for r in scenario_results:
        print(f"\n  {r.scenario.name} ({r.scenario.start} to {r.scenario.end})")
        if r.coverage_warning:
            print(f"    WARNING: {r.coverage_warning}")
        if r.n_days_available > 0:
            print(f"    Trading days available     : {r.n_days_available}")
            print(f"    Worst 1-day loss            : {fmt_inr(r.worst_1day_loss_inr)} ({fmt_pct(r.worst_1day_loss_pct)})")
            print(f"    Worst 10-day cumulative loss: {fmt_inr(r.cumulative_10day_loss_inr)} ({fmt_pct(r.cumulative_10day_loss_pct)})")
            print(f"    Full-window cumulative loss : {fmt_inr(r.cumulative_full_window_loss_inr)} ({fmt_pct(r.cumulative_full_window_loss_pct)})")

    subsection("5b. Hypothetical NIFTY Shock (Beta-Adjusted)")
    beta = None
    shocks = []
    try:
        benchmark_returns = load_benchmark_returns(BENCHMARK_TICKER, period=args.period)
        beta = estimate_portfolio_beta(pdata.returns, pdata.weights, benchmark_returns)
        shocks = hypothetical_index_shocks(beta, pdata.portfolio_value_inr)

        print(f"\n  Estimated portfolio beta to NIFTY 50: {beta:.3f}")
        for s in shocks:
            print(
                f"    NIFTY {fmt_pct(s.nifty_shock_pct, 0):>5} -> "
                f"portfolio {fmt_pct(s.estimated_portfolio_shock_pct):>7} "
                f"({fmt_inr(s.estimated_portfolio_impact_inr)})"
            )
        print(
            "\n  NOTE: this is a linear, instantaneous sensitivity "
            "approximation. It assumes a stable beta and ignores "
            "'correlation breakdown' in real crises - see section 6."
        )
    except (DataLoaderError, ValueError) as exc:
        print(f"\n  Could not compute beta-adjusted shocks: {exc}")

    # -- Methodology --------------------------------------------------------
    section("6. METHODOLOGY NOTES")
    print(
        textwrap.dedent(
            f"""
            Historical Simulation estimates portfolio risk by applying each
            historical day's ACTUAL return vector to the CURRENT portfolio
            weights (full revaluation), then taking the empirical quantile
            of the resulting P&L distribution as VaR, and the average of
            the tail beyond that quantile as Expected Shortfall (ES).

            Key assumptions / limitations:
              1. Stationarity - the lookback window is assumed representative
                 of near-future market behaviour.
              2. Equal weighting of past observations - every historical day
                 counts equally, regardless of recency ("ghosting effect").
              3. Lookback window sensitivity - results vary materially with
                 the chosen history length ({args.period} used here).
              4. Square-root-of-time scaling (section 1) is a regulatory
                 convention, not a validated result for this portfolio.
              5. True N-day historical VaR is an empirical cross-check but
                 uses overlapping windows, so observations are not independent.
              6. Beta-based stress sensitivity (section 5b) assumes a stable
                 linear relationship and no correlation breakdown.

            See README.md for the full methodology write-up, formulas, and
            suggested extensions (EWMA/GARCH volatility, fat-tailed Monte
            Carlo, true N-day Historical Simulation, etc.).
            """
        )
    )

    # -- HTML dashboard --------------------------------------------------------
    generated_reports = []
    if args.report_format in ("html", "both"):
        dashboard_path = _save_html_dashboard(
            pdata=pdata,
            pnl=pnl,
            hist_results=hist_results,
            es_result=es_result,
            comparison_df=comparison_df,
            model_risk_df=model_risk_df,
            diagnostics=diagnostics,
            bt=bt,
            scenario_results=scenario_results,
            beta=beta,
            shocks=shocks,
            args=args,
        )
        generated_reports.append(("HTML dashboard", dashboard_path))
    if args.report_format in ("excel", "both"):
        excel_path = _save_excel_report(
            pdata=pdata,
            pnl=pnl,
            comparison_df=comparison_df,
            model_risk_df=model_risk_df,
            diagnostics=diagnostics,
            bt=bt,
            scenario_results=scenario_results,
            beta=beta,
            shocks=shocks,
            args=args,
        )
        generated_reports.append(("Excel workbook", excel_path))

    if generated_reports:
        section("REPORT FILES")
        for label, path in generated_reports:
            print(f"\n  {label} saved to: {path}")

    section("REPORT COMPLETE")
    return 0


# ---------------------------------------------------------------------------
# HTML dashboard generation
# ---------------------------------------------------------------------------

PALETTE = ["#2563eb", "#0d9488", "#f59e0b", "#ef4444", "#7c3aed", "#16a34a", "#db2777", "#0891b2"]
CHART_FONT = dict(family="Inter, -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif", size=12, color="#1e293b")


def _save_html_dashboard(
    pdata,
    pnl: pd.Series,
    hist_results: dict,
    es_result,
    comparison_df: pd.DataFrame,
    model_risk_df: pd.DataFrame,
    diagnostics,
    bt,
    scenario_results: list,
    beta: float | None,
    shocks: list,
    args: argparse.Namespace,
) -> str:
    """Build a self-contained HTML dashboard (Plotly charts + tables) and
    save it to ``args.outdir``. Returns the path to the saved file.

    This gives users a visual, browser-based view of the analysis without
    needing to run `streamlit run app.py` — the file is fully standalone
    (Plotly is loaded from a CDN) and can be opened by double-clicking it.
    """
    import plotly.graph_objects as go

    os.makedirs(args.outdir, exist_ok=True)

    # --- Portfolio composition donut --------------------------------------------
    comp_fig = go.Figure(go.Pie(
        labels=pdata.tickers, values=pdata.weights, hole=0.55, sort=False,
        marker=dict(colors=PALETTE, line=dict(color="white", width=2)),
        textinfo="label+percent", textfont=dict(size=12),
    ))
    comp_fig.update_layout(
        title="Portfolio Composition", template="plotly_white", height=400,
        font=CHART_FONT, margin=dict(t=60, b=20, l=10, r=10),
        legend=dict(orientation="h", y=-0.1),
    )

    # --- Normalised price performance ---------------------------------------------
    norm_prices = pdata.prices / pdata.prices.iloc[0] * 100.0
    perf_fig = go.Figure()
    for i, col in enumerate(norm_prices.columns):
        perf_fig.add_trace(go.Scatter(
            x=norm_prices.index, y=norm_prices[col], mode="lines", name=col,
            line=dict(color=PALETTE[i % len(PALETTE)], width=1.8),
        ))
    perf_fig.update_layout(
        title="Normalised Price Performance (Base = 100)",
        xaxis_title=None, yaxis_title="Indexed Value",
        template="plotly_white", height=400, hovermode="x unified",
        font=CHART_FONT, margin=dict(t=60, b=20, l=10, r=10),
        legend=dict(orientation="h", y=-0.18),
    )

    # --- Return correlation heatmap -------------------------------------------------
    corr = pdata.returns.corr()
    heat_fig = go.Figure(go.Heatmap(
        z=corr.values, x=list(corr.columns), y=list(corr.columns),
        colorscale="RdBu", zmid=0, zmin=-1, zmax=1, reversescale=True,
        text=corr.round(2).values, texttemplate="%{text}",
        hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
        colorbar=dict(title="ρ"),
    ))
    heat_fig.update_layout(
        title="Return Correlation Matrix", template="plotly_white", height=420,
        font=CHART_FONT, margin=dict(t=60, b=20, l=10, r=10),
    )

    # --- Distribution histogram ------------------------------------------------
    hist_fig = go.Figure()
    hist_fig.add_trace(go.Histogram(
        x=pnl, nbinsx=80, name="Daily P&L (₹)",
        marker=dict(color="#2563eb", line=dict(color="white", width=0.3)), opacity=0.85,
    ))
    line_colors = {0.95: "#f59e0b", 0.99: "#ef4444"}
    for conf, result in hist_results.items():
        hist_fig.add_vline(
            x=-result.var_1day_inr,
            line_dash="dash",
            line_color=line_colors.get(conf, "#1e293b"),
            line_width=2,
            annotation_text=f"VaR {conf:.0%}: {fmt_inr(result.var_1day_inr)}",
            annotation_position="top",
            annotation_font=dict(size=11),
        )
    hist_fig.add_vline(
        x=-es_result.es_inr,
        line_dash="dot",
        line_color="#7c3aed",
        line_width=2,
        annotation_text=f"ES {es_result.es_confidence:.1%}: {fmt_inr(es_result.es_inr)}",
        annotation_position="bottom",
        annotation_font=dict(size=11),
    )
    hist_fig.update_layout(
        title="Portfolio Daily P&L Distribution (Historical Simulation)",
        xaxis_title="Daily Portfolio P&L (₹)",
        yaxis_title="Frequency (days)",
        template="plotly_white",
        height=460,
        font=CHART_FONT,
        bargap=0.05,
        margin=dict(t=60, b=20, l=10, r=10),
        showlegend=False,
    )

    # --- Backtest chart ----------------------------------------------------------
    bt_chart_html = ""
    if bt is not None:
        valid = bt.var_estimate.notna()
        bt_fig = go.Figure()
        bt_fig.add_trace(go.Scatter(
            x=bt.pnl.index[valid], y=bt.pnl[valid], mode="lines",
            name="Daily P&L (₹)", line=dict(color="#2563eb", width=1.2),
        ))
        bt_fig.add_trace(go.Scatter(
            x=bt.var_estimate.index[valid], y=-bt.var_estimate[valid], mode="lines",
            name=f"-VaR @ {bt.confidence:.0%}", line=dict(color="#f59e0b", width=1.8, dash="dash"),
        ))
        breach_idx = bt.breaches[valid & bt.breaches]
        if len(breach_idx) > 0:
            bt_fig.add_trace(go.Scatter(
                x=breach_idx.index, y=bt.pnl.loc[breach_idx.index], mode="markers",
                name="Breach", marker=dict(color="#ef4444", symbol="x", size=9, line=dict(width=2)),
            ))
        bt_fig.update_layout(
            title=f"Daily P&L vs. Rolling {args.backtest_window}-Day VaR Estimate",
            xaxis_title=None,
            yaxis_title="Daily P&L (₹)",
            template="plotly_white",
            height=460,
            hovermode="x unified",
            font=CHART_FONT,
            margin=dict(t=60, b=20, l=10, r=10),
            legend=dict(orientation="h", y=-0.15),
        )
        bt_chart_html = bt_fig.to_html(full_html=False, include_plotlyjs=False)

    # --- Tables --------------------------------------------------------------------
    display_df = comparison_df.copy()
    for col in display_df.columns:
        if col.endswith("(₹)"):
            display_df[col] = display_df[col].map(fmt_inr)
        elif col.endswith("(%)"):
            display_df[col] = display_df[col].map(fmt_pct)
    comparison_html = display_df.to_html(index=False, classes="data-table", border=0)

    model_risk_display = model_risk_df.copy()
    for col in model_risk_display.columns:
        if col.endswith("(₹)"):
            model_risk_display[col] = model_risk_display[col].map(fmt_inr)
        elif col.endswith("(%)"):
            model_risk_display[col] = model_risk_display[col].map(fmt_pct)
    model_risk_html = model_risk_display.to_html(index=False, classes="data-table", border=0)

    component_display = diagnostics.component_es.copy()
    component_display["ES Contribution (₹)"] = component_display["ES Contribution (₹)"].map(fmt_inr)
    component_display["Contribution (%)"] = component_display["Contribution (%)"].map(fmt_pct)
    component_html = component_display.to_html(index=False, classes="data-table", border=0)

    scenario_rows = []
    for r in scenario_results:
        if r.coverage_warning and r.n_days_available == 0:
            scenario_rows.append({
                "Scenario": r.scenario.name,
                "Window": f"{r.scenario.start} to {r.scenario.end}",
                "Worst 1-Day Loss": "N/A",
                "Worst 10-Day Loss": "N/A",
                "Full Window Loss": "N/A",
                "Note": r.coverage_warning,
            })
        else:
            scenario_rows.append({
                "Scenario": r.scenario.name,
                "Window": f"{r.scenario.start} to {r.scenario.end}",
                "Worst 1-Day Loss": f"{fmt_inr(r.worst_1day_loss_inr)} ({fmt_pct(r.worst_1day_loss_pct)})",
                "Worst 10-Day Loss": f"{fmt_inr(r.cumulative_10day_loss_inr)} ({fmt_pct(r.cumulative_10day_loss_pct)})",
                "Full Window Loss": f"{fmt_inr(r.cumulative_full_window_loss_inr)} ({fmt_pct(r.cumulative_full_window_loss_pct)})",
                "Note": r.coverage_warning or "",
            })
    scenario_html = pd.DataFrame(scenario_rows).to_html(index=False, classes="data-table", border=0, escape=False)

    shock_html = ""
    if shocks:
        shock_rows = [
            {
                "NIFTY Shock": fmt_pct(s.nifty_shock_pct, 0),
                "Portfolio Beta": f"{s.portfolio_beta:.3f}",
                "Est. Portfolio Shock": fmt_pct(s.estimated_portfolio_shock_pct),
                "Est. Portfolio Impact": fmt_inr(s.estimated_portfolio_impact_inr),
            }
            for s in shocks
        ]
        shock_html = pd.DataFrame(shock_rows).to_html(index=False, classes="data-table", border=0)

    # --- Summary cards -------------------------------------------------------------
    cards = []
    accent_for_conf = {0.95: "accent-amber", 0.99: "accent-red"}
    for conf in VAR_CONFIDENCE_LEVELS:
        r = hist_results[conf]
        accent = accent_for_conf.get(conf, "accent-blue")
        cards.append(
            f'<div class="card {accent}"><div class="card-label">1-Day VaR @ {conf:.0%}</div>'
            f'<div class="card-value">{fmt_inr(r.var_1day_inr)}</div>'
            f'<div class="card-sub">{fmt_pct(r.var_1day_pct)} of portfolio</div></div>'
        )
        cards.append(
            f'<div class="card {accent}"><div class="card-label">{SCALING_HORIZON_DAYS}-Day VaR @ {conf:.0%}</div>'
            f'<div class="card-value">{fmt_inr(r.var_10day_inr)}</div>'
            f'<div class="card-sub">{fmt_pct(r.var_10day_pct)} of portfolio (sqrt-time scaled)</div></div>'
        )
    cards.append(
        f'<div class="card accent-purple"><div class="card-label">ES @ {ES_CONFIDENCE_LEVEL:.1%}</div>'
        f'<div class="card-value">{fmt_inr(es_result.es_inr)}</div>'
        f'<div class="card-sub">{fmt_pct(es_result.es_pct)} of portfolio (FRTB)</div></div>'
    )

    diagnostic_cards = f"""
    <div class="card accent-blue"><div class="card-label">Annualized Volatility</div>
      <div class="card-value">{fmt_pct(diagnostics.annualized_volatility)}</div>
      <div class="card-sub">Daily mean return {fmt_pct(diagnostics.mean_daily_return, 3)}</div></div>
    <div class="card accent-red"><div class="card-label">Max Drawdown</div>
      <div class="card-value">{fmt_pct(diagnostics.max_drawdown_pct)}</div>
      <div class="card-sub">{diagnostics.max_drawdown_start.date()} to {diagnostics.max_drawdown_end.date()}</div></div>
    <div class="card accent-amber"><div class="card-label">True {SCALING_HORIZON_DAYS}-Day VaR @ 99%</div>
      <div class="card-value">{fmt_inr(diagnostics.true_horizon_var_inr)}</div>
      <div class="card-sub">{fmt_pct(diagnostics.true_horizon_var_pct)} from overlapping compounded windows</div></div>
    <div class="card accent-purple"><div class="card-label">Tail Shape</div>
      <div class="card-value">Skew {diagnostics.skewness:.2f}</div>
      <div class="card-sub">Excess kurtosis {diagnostics.excess_kurtosis:.2f}</div></div>
    """

    backtest_section = ""
    if bt is not None:
        k = bt.kupiec
        tl = bt.traffic_light
        zone_class = {"Green": "zone-green", "Yellow": "zone-yellow", "Red": "zone-red"}.get(tl.name, "")
        zone_accent = {"Green": "accent-green", "Yellow": "accent-amber", "Red": "accent-red"}.get(tl.name, "accent-blue")
        backtest_section = f"""
  <div class="section-title">Backtesting</div>
  <div class="cards">
    <div class="card accent-blue"><div class="card-label">Breaches / Expected</div>
      <div class="card-value">{k.n_breaches} / {k.expected_breaches:.2f}</div>
      <div class="card-sub">{k.n_observations:,} observations, {bt.confidence:.0%} confidence</div></div>
    <div class="card {zone_accent}"><div class="card-label">Basel Traffic-Light</div>
      <div class="card-value {zone_class}">{tl.name}</div>
      <div class="card-sub">{tl.description}</div></div>
    <div class="card accent-blue"><div class="card-label">Kupiec POF Test</div>
      <div class="card-value">p = {k.p_value:.4f}</div>
      <div class="card-sub">{k.verdict}</div></div>
  </div>
  <div class="panel">{bt_chart_html}</div>
        """

    weights_str = ", ".join(f"{t}: {w:.1%}" for t, w in zip(pdata.tickers, pdata.weights))
    beta_str = f"{beta:.3f}" if beta is not None else "N/A"
    generated_at = pd.Timestamp.now().strftime("%d %b %Y, %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Portfolio VaR Dashboard</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  :root {{
    --bg: #f7f8fa;
    --panel: #ffffff;
    --ink: #111827;
    --text: #273142;
    --muted: #667085;
    --border: #dde3ea;
    --blue: #1f6feb;
    --teal: #008a7c;
    --amber: #b7791f;
    --red: #c2413b;
    --purple: #6d5bd0;
    --green: #1f8f55;
    --shadow: 0 18px 45px rgba(17,24,39,0.08);
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    margin: 0; background: var(--bg); color: var(--text); line-height: 1.5;
  }}
  .container {{ max-width: 1280px; margin: 0 auto; padding: 0 28px 64px; }}
  header.hero {{
    background:
      radial-gradient(circle at 72% 10%, rgba(31,111,235,0.16), transparent 28%),
      linear-gradient(135deg, #f9fafb 0%, #eef3f8 48%, #f7f8fa 100%);
    border-bottom: 1px solid var(--border);
    color: var(--ink); padding: 34px 0 24px; margin-bottom: 28px;
  }}
  header.hero .container {{ padding-bottom: 0; }}
  header.hero h1 {{ margin: 0 0 8px; font-size: clamp(28px, 4vw, 48px); line-height: 1.02; letter-spacing: -0.02em; font-weight: 760; }}
  header.hero .subtitle {{ font-size: 15px; color: var(--muted); max-width: 760px; margin-bottom: 24px; }}
  header.hero .meta-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 10px; font-size: 13px;
  }}
  header.hero .meta-grid div {{ background: rgba(255,255,255,0.72); border: 1px solid rgba(221,227,234,0.9); border-radius: 8px; padding: 12px 14px; }}
  header.hero .meta-grid div span {{ display: block; color: var(--muted); font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 3px;}}
  header.hero .meta-grid div strong {{ font-size: 15px; font-weight: 650; color: var(--ink); }}
  .section-title {{
    font-size: 19px; font-weight: 720; margin: 42px 0 16px;
    padding-bottom: 10px; border-bottom: 1px solid var(--border); color: var(--ink);
  }}
  .section-title:first-of-type {{ margin-top: 0; }}
  h3 {{ font-size: 15px; font-weight: 600; margin: 24px 0 10px; color: var(--text); }}
  .panel {{
    background: var(--panel); border-radius: 8px; padding: 18px;
    border: 1px solid var(--border); box-shadow: var(--shadow);
    margin-bottom: 20px; overflow-x: auto;
  }}
  .charts-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(min(440px, 100%), 1fr)); gap: 20px; margin-bottom: 20px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 20px; }}
  .card {{
    background: var(--panel); border-radius: 8px; padding: 16px 18px;
    border: 1px solid var(--border); box-shadow: 0 8px 24px rgba(17,24,39,0.05);
    border-top: 3px solid var(--blue);
  }}
  .card.accent-blue {{ border-top-color: var(--blue); }}
  .card.accent-amber {{ border-top-color: var(--amber); }}
  .card.accent-red {{ border-top-color: var(--red); }}
  .card.accent-purple {{ border-top-color: var(--purple); }}
  .card.accent-green {{ border-top-color: var(--green); }}
  .card-label {{ font-size: 11.5px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.06em; font-weight: 600; }}
  .card-value {{ font-size: clamp(21px, 2.5vw, 28px); font-weight: 760; margin: 6px 0 3px; color: var(--ink); }}
  .card-sub {{ font-size: 12.5px; color: var(--muted); }}
  .zone-green {{ color: var(--green); }}
  .zone-yellow {{ color: var(--amber); }}
  .zone-red {{ color: var(--red); }}
  table.data-table {{ border-collapse: collapse; width: 100%; font-size: 13.5px; }}
  table.data-table thead th {{
    background: #f8fafc; color: var(--muted); text-transform: uppercase; font-size: 11px;
    letter-spacing: 0.04em; font-weight: 700; padding: 10px 12px; text-align: right;
    border-bottom: 2px solid var(--border); white-space: nowrap;
  }}
  table.data-table td {{ padding: 9px 12px; border-bottom: 1px solid var(--border); text-align: right; white-space: nowrap; }}
  table.data-table th:first-child, table.data-table td:first-child,
  table.data-table th:nth-child(2), table.data-table td:nth-child(2) {{ text-align: left; white-space: normal; }}
  table.data-table tbody tr:nth-child(even) {{ background: #fbfcfe; }}
  table.data-table tbody tr:hover {{ background: #eef2ff; }}
  .note {{ font-size: 13px; color: var(--muted); line-height: 1.6; margin: 10px 2px; }}
  .footer {{ text-align: center; color: var(--muted); font-size: 12px; margin-top: 48px; padding-top: 20px; border-top: 1px solid var(--border); }}
  @media (max-width: 760px) {{
    .container {{ padding-left: 14px; padding-right: 14px; }}
    header.hero {{ padding-top: 24px; }}
    .panel {{ padding: 12px; border-radius: 8px; }}
    .cards {{ grid-template-columns: 1fr; }}
    table.data-table {{ font-size: 12px; }}
    table.data-table td, table.data-table thead th {{ padding: 8px 9px; }}
  }}
</style>
</head>
<body>
<header class="hero">
  <div class="container">
    <h1>Portfolio Value at Risk Dashboard</h1>
    <div class="subtitle">Historical Simulation, EWMA-filtered scenarios, Student-t tails, Monte Carlo, backtesting, and stress testing for an NSE equity portfolio.</div>
    <div class="meta-grid">
      <div><span>Tickers</span><strong>{", ".join(pdata.tickers)}</strong></div>
      <div><span>Weights</span><strong>{weights_str}</strong></div>
      <div><span>Portfolio Value</span><strong>{fmt_inr(pdata.portfolio_value_inr)}</strong></div>
      <div><span>History</span><strong>{len(pdata.returns):,} days ({pdata.returns.index[0].date()} &ndash; {pdata.returns.index[-1].date()})</strong></div>
      <div><span>Generated</span><strong>{generated_at}</strong></div>
    </div>
  </div>
</header>

<div class="container">

  <div class="section-title">Portfolio Overview</div>
  <div class="charts-grid">
    <div class="panel">{comp_fig.to_html(full_html=False, include_plotlyjs=False)}</div>
    <div class="panel">{perf_fig.to_html(full_html=False, include_plotlyjs=False)}</div>
  </div>
  <div class="panel">{heat_fig.to_html(full_html=False, include_plotlyjs=False)}</div>

  <div class="section-title">Value at Risk &amp; Expected Shortfall</div>
  <div class="cards">
    {''.join(cards)}
  </div>
  <div class="panel">{hist_fig.to_html(full_html=False, include_plotlyjs=False)}</div>
  <p class="note">10-day figures use the Basel sqrt-of-time convention
  (1-day VaR &times; &radic;{SCALING_HORIZON_DAYS}), which assumes i.i.d. returns
  and can understate risk under autocorrelation or fat tails.</p>

  <div class="section-title">Method Comparison</div>
  <div class="panel">{comparison_html}</div>
  <h3>Model Risk / Dispersion</h3>
  <div class="panel">{model_risk_html}</div>

  <div class="section-title">Risk Diagnostics</div>
  <div class="cards">{diagnostic_cards}</div>
  <h3>Component Expected Shortfall @ {ES_CONFIDENCE_LEVEL:.1%}</h3>
  <div class="panel">{component_html}</div>

  {backtest_section}

  <div class="section-title">Stress Testing</div>
  <h3>Historical Crisis Scenario Replay</h3>
  <div class="panel">{scenario_html}</div>
  <h3>Hypothetical NIFTY Shock (Beta-Adjusted)</h3>
  <p class="note">Estimated portfolio beta to NIFTY 50: <strong>{beta_str}</strong></p>
  <div class="panel">{shock_html}</div>
  <p class="note">Linear, instantaneous sensitivity approximation &mdash; assumes a
  stable beta and ignores correlation breakdown in real crises.</p>

  <div class="footer">Portfolio VaR Calculator &mdash; for educational / portfolio-demonstration purposes only. Not investment advice.</div>

</div>
</body>
</html>"""

    out_path = os.path.join(args.outdir, "var_dashboard.html")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(html)

    return os.path.abspath(out_path)


def _save_excel_report(
    pdata,
    pnl: pd.Series,
    comparison_df: pd.DataFrame,
    model_risk_df: pd.DataFrame,
    diagnostics,
    bt,
    scenario_results: list,
    beta: float | None,
    shocks: list,
    args: argparse.Namespace,
) -> str:
    """Save a structured Excel risk pack for offline review."""
    os.makedirs(args.outdir, exist_ok=True)
    out_path = os.path.join(args.outdir, "var_risk_pack.xlsx")

    summary_df = pd.DataFrame(
        [
            {"Metric": "Portfolio Value", "Value": pdata.portfolio_value_inr},
            {"Metric": "Tickers", "Value": ", ".join(pdata.tickers)},
            {"Metric": "Weights", "Value": ", ".join(f"{t}: {w:.2%}" for t, w in zip(pdata.tickers, pdata.weights))},
            {"Metric": "History Start", "Value": pdata.returns.index[0].date().isoformat()},
            {"Metric": "History End", "Value": pdata.returns.index[-1].date().isoformat()},
            {"Metric": "Observations", "Value": len(pdata.returns)},
            {"Metric": "Annualized Volatility", "Value": diagnostics.annualized_volatility},
            {"Metric": "Daily Mean Return", "Value": diagnostics.mean_daily_return},
            {"Metric": "Daily Skewness", "Value": diagnostics.skewness},
            {"Metric": "Excess Kurtosis", "Value": diagnostics.excess_kurtosis},
            {"Metric": "Max Drawdown", "Value": diagnostics.max_drawdown_pct},
            {"Metric": "True 10-Day Historical VaR @ 99%", "Value": diagnostics.true_horizon_var_inr},
            {"Metric": "True 10-Day Historical ES @ 99%", "Value": diagnostics.true_horizon_es_inr},
            {"Metric": "Portfolio Beta", "Value": beta if beta is not None else "N/A"},
        ]
    )

    scenario_rows = []
    for r in scenario_results:
        scenario_rows.append(
            {
                "Scenario": r.scenario.name,
                "Window": f"{r.scenario.start} to {r.scenario.end}",
                "Trading Days Available": r.n_days_available,
                "Worst 1-Day Loss": r.worst_1day_loss_inr,
                "Worst 10-Day Loss": r.cumulative_10day_loss_inr,
                "Full Window Loss": r.cumulative_full_window_loss_inr,
                "Note": r.coverage_warning or "",
            }
        )

    shock_df = pd.DataFrame(
        [
            {
                "NIFTY Shock": s.nifty_shock_pct,
                "Portfolio Beta": s.portfolio_beta,
                "Estimated Portfolio Shock": s.estimated_portfolio_shock_pct,
                "Estimated INR Impact": s.estimated_portfolio_impact_inr,
            }
            for s in shocks
        ]
    )

    pnl_df = pd.DataFrame({"Date": pnl.index, "Portfolio P&L": pnl.values})

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Executive Summary", index=False)
        comparison_df.to_excel(writer, sheet_name="Model Comparison", index=False)
        model_risk_df.to_excel(writer, sheet_name="Model Risk", index=False)
        diagnostics.component_es.to_excel(writer, sheet_name="Component ES", index=False)
        pd.DataFrame(scenario_rows).to_excel(writer, sheet_name="Stress Scenarios", index=False)
        shock_df.to_excel(writer, sheet_name="NIFTY Shocks", index=False)
        pnl_df.to_excel(writer, sheet_name="Daily PnL", index=False)
        pdata.returns.reset_index(names="Date").to_excel(writer, sheet_name="Asset Returns", index=False)
        if bt is not None:
            backtest_df = pd.DataFrame(
                {
                    "Date": bt.pnl.index,
                    "Realized P&L": bt.pnl.values,
                    "VaR Estimate": bt.var_estimate.values,
                    "Breach": bt.breaches.values,
                }
            )
            backtest_df.to_excel(writer, sheet_name="Backtest", index=False)

        workbook = writer.book
        for worksheet in workbook.worksheets:
            worksheet.freeze_panes = "A2"
            for column_cells in worksheet.columns:
                max_len = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column_cells)
                worksheet.column_dimensions[column_cells[0].column_letter].width = min(max(max_len + 2, 12), 42)

    return os.path.abspath(out_path)


if __name__ == "__main__":
    sys.exit(main())
