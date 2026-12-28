#!/usr/bin/env python3
"""
run_research_backend.py
───────────────────────
Research and paper-trading backend for the SPY AI forecasting project.

Implements a 30-minute directional forecast experiment on SPY 5-minute bars.
Walk-forward validation, feature ablation, price-level testing, and paper trading
are all self-contained in the spy_ai_model/research/ module.

Subcommands
────────────
  backfill      Download and cache SPY 5m bars (Polygon preferred, yfinance fallback)
  train         Walk-forward validation with 30-min horizon; saves OOS predictions
  evaluate      Feature-contribution ablation + price-level encounter analysis
  replay        Paper-trading simulation with spread / slippage / drawdown report
  leakage-check Five leakage detection tests (structural + model-based)
  pit-replay    Single-bar PIT replay: frozen model, entry/exit trace, leakage verify

Typical workflow
────────────────
  # 1. Download data (set POLYGON_API_KEY for full history, else yfinance fallback)
  export POLYGON_API_KEY=<your_key>
  python run_research_backend.py backfill --days 90

  # 2. Walk-forward train (30-min horizon = 6 bars at 5m)
  python run_research_backend.py train

  # 3. Feature ablation + level reactions
  python run_research_backend.py evaluate

  # 4. Paper-trading replay (uses OOS preds from train)
  python run_research_backend.py replay

  # 5. Leakage tests
  python run_research_backend.py leakage-check

Non-SPY tickers or other intervals
────────────────────────────────────
  The backend is wired for SPY 5m. Models trained on other tickers have not been
  validated and may need different regularisation presets.

⚠️  POLYGON_API_KEY security
─────────────────────────────
  export POLYGON_API_KEY=<your_key>
  Never hardcode or commit your API key to git.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("research_backend")

RESEARCH_DIR = ROOT / "research"
CACHE_DIR    = RESEARCH_DIR / "cache"
RESULTS_DIR  = RESEARCH_DIR / "results"
REPORT_DIR   = RESEARCH_DIR / "reports"


# ── subcommands ───────────────────────────────────────────────────────────────

def cmd_backfill(args):
    """Download and cache SPY 5m bars."""
    from research.data_store import backfill, describe_cache

    backfill(
        days=args.days,
        start=getattr(args, "start", None),
        end=getattr(args, "end",   None),
        cache_dir=CACHE_DIR,
        provider=args.provider,
    )
    info = describe_cache(CACHE_DIR)
    logger.info(
        "Cache summary:\n"
        "  Range    : %s → %s\n"
        "  Sessions : %d  (partial: %d)\n"
        "  Bars     : %d\n"
        "  File     : %s",
        info["first_date"], info["last_date"],
        info["n_sessions"],  info["partial_sessions"],
        info["n_bars"],
        info["cache_path"],
    )


def cmd_train(args):
    """Walk-forward validation with the 30-min horizon."""
    import numpy as np
    import pandas as pd
    from research.data_store import load_cached
    from data.dataset_builder import build_dataset
    from evaluation.walk_forward import walk_forward_cv
    from evaluation.metrics_report import generate_report
    from config import DIRECTION_PARAMS_MODERATE

    logger.info("=== TRAIN  horizon=%d bars (%.0f min at 5m) ===", args.horizon, args.horizon * 5)

    df_raw = load_cached(CACHE_DIR)
    logger.info(
        "Loaded %d bars  %s → %s",
        len(df_raw), df_raw.index[0].date(), df_raw.index[-1].date(),
    )

    df_model = build_dataset(df_raw, horizon_dir=args.horizon, horizon_range=args.horizon)
    logger.info("Dataset: %d rows, %d features", len(df_model), len(df_model.columns) - 2)

    wf = walk_forward_cv(df_model, direction_params=DIRECTION_PARAMS_MODERATE)
    if not wf["fold_results"]:
        logger.error(
            "No valid folds produced. Backfill more data:\n"
            "  python run_research_backend.py backfill --days 120"
        )
        sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = generate_report(wf, report_dir=REPORT_DIR)

    # Persist OOS predictions so 'replay' and 'evaluate' can load them
    np.save(RESULTS_DIR / "oos_dir_proba.npy",  wf["oos_dir_proba"])
    np.save(RESULTS_DIR / "oos_dir_true.npy",   wf["oos_dir_true"])
    np.save(RESULTS_DIR / "oos_range_pred.npy", wf["oos_range_pred"])
    pd.Series(wf["oos_index"]).to_csv(RESULTS_DIR / "oos_index.csv", index=False)

    _print_train_summary(summary)


def cmd_evaluate(args):
    """Feature ablation + price-level encounter analysis."""
    from research.data_store import load_cached
    from research.level_tester import run_level_reactions
    from research.ablation import run_ablation
    from data.dataset_builder import build_dataset

    logger.info("=== EVALUATE  horizon=%d bars ===", args.horizon)

    df_raw   = load_cached(CACHE_DIR)
    df_model = build_dataset(df_raw, horizon_dir=args.horizon, horizon_range=args.horizon)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_levels:
        logger.info("--- Price-level reaction analysis ---")
        _, summary = run_level_reactions(df_raw, horizon_bars=args.horizon, report_dir=REPORT_DIR)
        if not summary.empty:
            logger.info("Level summary:\n%s", summary.to_string(index=False))

    if not args.skip_ablation:
        groups = [g.strip() for g in args.groups.split(",")] if args.groups else None
        logger.info("--- Feature ablation ---")
        result = run_ablation(df_model, groups=groups, report_dir=REPORT_DIR)
        logger.info(
            "\nFeature contribution table:\n%s",
            result[["group", "n_features", "dir_brier", "dir_auc",
                     "dir_logloss"]].to_string(index=False),
        )

    logger.info("Evaluate complete. Reports → %s", REPORT_DIR)


def cmd_replay(args):
    """Paper-trading simulation using OOS predictions from 'train'."""
    import numpy as np
    import pandas as pd
    from research.data_store import load_cached
    from research.paper_trader import run_paper_policy

    logger.info(
        "=== REPLAY  threshold=%.2f  horizon=%d bars  cost=%.1fbp+%.1fbp ===",
        args.threshold, args.horizon, args.spread, args.slippage,
    )

    proba_path = RESULTS_DIR / "oos_dir_proba.npy"
    index_path = RESULTS_DIR / "oos_index.csv"
    if not proba_path.exists():
        logger.error(
            "OOS predictions not found. Run 'train' first:\n"
            "  python run_research_backend.py train"
        )
        sys.exit(1)

    oos_proba = np.load(proba_path)
    oos_index = pd.DatetimeIndex(pd.read_csv(index_path).squeeze())

    df_raw = load_cached(CACHE_DIR)

    _, summary = run_paper_policy(
        df_raw          = df_raw,
        oos_dir_proba   = oos_proba,
        oos_index       = oos_index,
        horizon_bars    = args.horizon,
        long_threshold  = args.threshold,
        short_threshold = 1.0 - args.threshold,
        spread_bp       = args.spread,
        commission_bp   = 0.5,
        slippage_bp     = args.slippage,
        report_dir      = REPORT_DIR,
    )

    if summary:
        _print_paper_summary(summary)


def cmd_pit_replay(args):
    """Point-in-time replay for one decision bar with frozen model and leakage verification."""
    import pandas as pd
    from research.data_store import load_cached
    from research.pit_replay import find_level_bar, replay_one_bar, pit_verify

    logger.info("=== PIT REPLAY  threshold=%.2f  horizon=%d bars ===",
                args.threshold, args.horizon)

    df_raw = load_cached(CACHE_DIR)
    logger.info("Loaded %d bars  %s → %s",
                len(df_raw), df_raw.index[0].date(), df_raw.index[-1].date())

    # resolve decision bar
    if args.bar:
        try:
            decision_time = pd.Timestamp(args.bar)
            if decision_time not in df_raw.index:
                raise KeyError
        except (ValueError, KeyError):
            logger.error("Bar '%s' not found in cache. Available range: %s → %s",
                         args.bar, df_raw.index[0], df_raw.index[-1])
            sys.exit(1)
    else:
        decision_time = find_level_bar(df_raw, min_session=10, threshold=0.0015)
        if decision_time is None:
            logger.error("No price-level encounter found in cache. Use --bar to specify one manually.")
            sys.exit(1)
        logger.info("Auto-detected level encounter bar: %s", decision_time)

    # run PIT replay
    try:
        result = replay_one_bar(
            df_raw,
            decision_time,
            threshold=args.threshold,
            get_news=args.news,
        )
    except Exception as exc:
        logger.error("pit-replay failed: %s", exc, exc_info=True)
        sys.exit(1)

    # print structured trace
    logger.info(
        "\n"
        "╔══════════════════════════════════════════════════════════════╗\n"
        "║                    PIT REPLAY TRACE                         ║\n"
        "╠══════════════════════════════════════════════════════════════╣\n"
        "║  TIMING                                                      ║\n"
        "║    Decision (last bar close)  : %-28s ║\n"
        "║    Target end (+%d bars)       : %-28s ║\n"
        "║    Entry (next bar open)      : %-28s ║\n"
        "║    Exit  (target bar open)    : %-28s ║\n"
        "╠══════════════════════════════════════════════════════════════╣\n"
        "║  LEVEL                                                       ║\n"
        "║    Type                       : %-28s ║\n"
        "║    Value                      : %-28s ║\n"
        "║    Knowable at                : %-28s ║\n"
        "╠══════════════════════════════════════════════════════════════╣\n"
        "║  MODEL  (trained before %s)                       ║\n"
        "║    Features used              : %-28s ║\n"
        "║    P(up 30 min)               : %-28s ║\n"
        "║    Range forecast             : %-28s ║\n"
        "║    Action                     : %-28s ║\n"
        "║    Training labels end before : %-28s ║\n"
        "╠══════════════════════════════════════════════════════════════╣\n"
        "║  NEWS                                                        ║\n"
        "║    Status                     : %-28s ║\n"
        "║    PIT cut (T − %d min)        : %-28s ║\n"
        "╠══════════════════════════════════════════════════════════════╣\n"
        "║  PRIOR ENCOUNTERS (%s)                           ║\n"
        "║    Count (before this date)   : %-28s ║\n"
        "║    Sessions seen              : %-28s ║\n"
        "║    Bounce rate ON level       : %-28s ║\n"
        "║    Bounce rate OFF level      : %-28s ║\n"
        "╠══════════════════════════════════════════════════════════════╣\n"
        "║  OUTCOME                                                     ║\n"
        "║    Entry price                : %-28s ║\n"
        "║    Exit price                 : %-28s ║\n"
        "║    Gross return               : %-28s ║\n"
        "║    Cost (round-trip)          : %-28s ║\n"
        "║    Net P&L                    : %-28s ║\n"
        "║    Realized direction         : %-28s ║\n"
        "╚══════════════════════════════════════════════════════════════╝",
        str(result.decision_time),
        args.horizon, str(result.target_end_time),
        str(result.entry_time),
        str(result.exit_time),
        result.level_type,
        f"{result.level_value:.4f}",
        str(result.level_knowable_at),
        result.model_trained_before or "?",
        result.n_features_used,
        f"{result.dir_prob:.4f}  ({result.dir_prob:.1%})",
        f"{result.range_pred:.6f}",
        result.action.upper(),
        "YES" if result.training_labels_clean else "NO (FAIL)",
        result.news_status,
        5, str(result.news_pit_cut) if result.news_pit_cut else "N/A",
        result.level_type,
        result.n_prior_encounters,
        result.n_prior_sessions,
        f"{result.bounce_rate_on_level:.2%}",
        f"{result.bounce_rate_off_level:.2%}",
        f"{result.entry_price:.4f}",
        f"{result.exit_price:.4f}",
        f"{result.gross_return_bp:+.2f} bp",
        f"{result.cost_bp * 2:.1f} bp",
        f"{result.net_pnl_bp:+.2f} bp",
        {1: "UP ✓" if result.action == "long" else "UP ✗", -1: "DOWN ✓" if result.action == "short" else "DOWN ✗", 0: "FLAT"}.get(result.realized_direction, "?"),
    )

    if result.news_features:
        logger.info("News features (PIT-correct):\n%s",
                    "\n".join(f"  {k}: {v}" for k, v in result.news_features.items()))

    # PIT verification
    logger.info("--- PIT verification (strip future data, re-predict) ---")
    try:
        match, msg = pit_verify(df_raw, result)
        result.pit_verified = True
        result.pit_match    = match
        logger.info(msg)
        if not match:
            logger.error("PIT VERIFICATION FAILED: future data affected the prediction.")
    except Exception as exc:
        logger.warning("PIT verification skipped: %s", exc)

    # save trace
    import json
    trace_path = REPORT_DIR / "pit_replay_trace.json"
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w") as f:
        json.dump(result.as_dict(), f, indent=2, default=str)
    logger.info("Trace saved → %s", trace_path)


def cmd_leakage_check(args):
    """Run all five leakage detection tests."""
    from research.data_store import load_cached
    from research.leakage_guard import run_leakage_tests
    from data.dataset_builder import build_dataset

    logger.info("=== LEAKAGE CHECK  horizon=%d bars ===", args.horizon)

    df_raw   = load_cached(CACHE_DIR)
    df_model = build_dataset(df_raw, horizon_dir=args.horizon, horizon_range=args.horizon)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result = run_leakage_tests(df_model, report_dir=REPORT_DIR)

    n_fail = int((result["result"] == "FAIL").sum())
    if n_fail:
        logger.warning(
            "%d leakage test(s) FAILED. Review %s/leakage_test_results.csv",
            n_fail, REPORT_DIR,
        )
        sys.exit(1)
    else:
        logger.info("All leakage tests PASSED.")


# ── pretty-print helpers ──────────────────────────────────────────────────────

def _print_train_summary(s: dict):
    logger.info(
        "\n"
        "╔══════════════════════════════════════════╗\n"
        "║        WALK-FORWARD RESULTS (OOS)        ║\n"
        "╠══════════════════════════════════════════╣\n"
        "║  Direction model                         ║\n"
        "║    AUC      : %-27s ║\n"
        "║    Log-loss : %-27s ║\n"
        "║    Brier    : %-27s ║\n"
        "╠══════════════════════════════════════════╣\n"
        "║  Range model                             ║\n"
        "║    MAE      : %-27s ║\n"
        "║    R²       : %-27s ║\n"
        "╠══════════════════════════════════════════╣\n"
        "║  Folds: %-4d   OOS rows: %-15d ║\n"
        "╚══════════════════════════════════════════╝",
        f"{s['dir_auc']:.4f}",
        f"{s['dir_logloss']:.4f}",
        f"{s['dir_brier']:.4f}",
        f"{s['rng_mae']:.6f}",
        f"{s['rng_r2']:.4f}",
        s["n_folds"],
        s["n_oos_rows"],
    )


def _print_paper_summary(s: dict):
    logger.info(
        "\n"
        "╔══════════════════════════════════════════╗\n"
        "║          PAPER TRADING RESULTS           ║\n"
        "╠══════════════════════════════════════════╣\n"
        "║  Trades     : %-27s ║\n"
        "║  Long/Short : %-27s ║\n"
        "╠══════════════════════════════════════════╣\n"
        "║  Total net  : %-27s ║\n"
        "║  Ann. return: %-27s ║\n"
        "║  Sharpe     : %-27s ║\n"
        "║  Max DD     : %-27s ║\n"
        "╠══════════════════════════════════════════╣\n"
        "║  Win rate   : %-27s ║\n"
        "║  Avg P&L    : %-27s ║\n"
        "║  Cost/trade : %-27s ║\n"
        "╚══════════════════════════════════════════╝",
        s["n_trades"],
        f"long={s['n_long']}  short={s['n_short']}",
        f"{s['total_net_return']:.2%}",
        f"{s['annualised_return']:.2%}",
        f"{s['sharpe_ratio']:.3f}",
        f"{s['max_drawdown']:.2%}",
        f"{s['win_rate']:.2%}",
        f"{s['avg_net_pnl_bp']:.2f} bp",
        f"{s['cost_per_trade_bp']:.2f} bp round-trip",
    )


# ── argument parser ───────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_research_backend.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    # ── backfill ──────────────────────────────────────────────────────────────
    bf = sub.add_parser(
        "backfill",
        help="Download and cache SPY 5m bars",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=(
            "Download SPY 5-minute bars and cache them to Parquet.\n\n"
            "  export POLYGON_API_KEY=<your_key>  # for Polygon (recommended)\n"
            "  python run_research_backend.py backfill --days 90\n"
            "  python run_research_backend.py backfill --start 2024-01-01 --end 2024-12-31\n"
            "\n"
            "Polygon supports up to 2 years of 5m history. yfinance fallback is\n"
            "limited to ~60 calendar days."
        ),
    )
    bf.add_argument("--days",     type=int, default=90,
                    help="Lookback calendar days (default: 90)")
    bf.add_argument("--start",    default=None, metavar="YYYY-MM-DD",
                    help="Start date (overrides --days)")
    bf.add_argument("--end",      default=None, metavar="YYYY-MM-DD",
                    help="End date (default: today)")
    bf.add_argument("--provider", default="auto",
                    choices=["auto", "polygon", "yfinance"],
                    help="Data provider (auto: Polygon if POLYGON_API_KEY set, else yfinance)")

    # ── train ─────────────────────────────────────────────────────────────────
    tr = sub.add_parser(
        "train",
        help="Walk-forward validation with 30-min horizon",
        description=(
            "Run walk-forward cross-validation on the cached 5m bars.\n"
            "Uses HORIZON_BARS=6 (30 min) by default.\n"
            "OOS predictions are saved to research/results/ for 'replay'.\n"
        ),
    )
    tr.add_argument("--horizon", type=int, default=6,
                    help="Direction horizon in bars (default: 6 → 30 min at 5m)")

    # ── evaluate ──────────────────────────────────────────────────────────────
    ev = sub.add_parser(
        "evaluate",
        help="Feature ablation + price-level reactions",
        description=(
            "Run two analyses:\n"
            "  1. Price-level encounter analysis (prior H/L/C, ORB)\n"
            "  2. Feature contribution ablation study (5 groups)\n\n"
            "Results saved to research/reports/.\n"
        ),
    )
    ev.add_argument("--horizon", type=int, default=6,
                    help="Horizon in bars (default: 6)")
    ev.add_argument("--groups", default=None, metavar="g1,g2,...",
                    help=(
                        "Comma-separated ablation groups to run "
                        "(default: all; choices: baseline,price_vol,plus_levels,plus_news,all)"
                    ))
    ev.add_argument("--skip-levels",   action="store_true",
                    help="Skip price-level reaction analysis")
    ev.add_argument("--skip-ablation", action="store_true",
                    help="Skip feature ablation study")

    # ── replay ────────────────────────────────────────────────────────────────
    rp = sub.add_parser(
        "replay",
        help="Paper-trading simulation",
        description=(
            "Replay OOS predictions (from 'train') through a paper policy.\n"
            "Requires a prior 'train' run.\n\n"
            "  python run_research_backend.py replay\n"
            "  python run_research_backend.py replay --threshold 0.57 --spread 1.0\n"
        ),
    )
    rp.add_argument("--horizon",   type=int,   default=6,
                    help="Hold period in bars (default: 6)")
    rp.add_argument("--threshold", type=float, default=0.55,
                    help=(
                        "Long entry threshold (default: 0.55). "
                        "Short entry threshold = 1 − threshold."
                    ))
    rp.add_argument("--spread",    type=float, default=0.5,
                    help="Half bid-ask spread in bp (default: 0.5)")
    rp.add_argument("--slippage",  type=float, default=0.5,
                    help="Slippage in bp (default: 0.5)")

    # ── pit-replay ────────────────────────────────────────────────────────────
    pr = sub.add_parser(
        "pit-replay",
        help="Point-in-time replay for one decision bar; verifies no future leakage",
        description=(
            "Pick a bar with a price-level encounter, train a frozen model on data\n"
            "strictly before that date, compute features using only past bars, make\n"
            "a prediction, record entry/exit, and verify by stripping future data\n"
            "and re-running. Result must be bit-for-bit identical.\n\n"
            "Also reports prior encounter stats and optionally joins news features.\n"
        ),
    )
    pr.add_argument("--bar",       type=str,   default=None,
                    help="Decision bar timestamp (e.g. '2023-03-15 10:30:00'). "
                         "Auto-detected from cache if omitted.")
    pr.add_argument("--threshold", type=float, default=0.52,
                    help="Direction probability threshold for long signal (default: 0.52)")
    pr.add_argument("--news",      action="store_true",
                    help="Attempt to fetch Polygon news (requires POLYGON_API_KEY)")
    pr.add_argument("--horizon",   type=int,   default=6,
                    help="Hold horizon in bars (default: 6)")

    # ── leakage-check ─────────────────────────────────────────────────────────
    lc = sub.add_parser(
        "leakage-check",
        help="Run all five leakage detection tests",
        description=(
            "Run five tests to detect data leakage:\n"
            "  1. FEATURE_TIMESTAMPS   – structural index / NaN checks\n"
            "  2. ZERO_VARIANCE        – zero-variance feature detection\n"
            "  3. LABEL_SHUFFLE        – shuffled labels → AUC collapse\n"
            "  4. TIME_REVERSAL        – reversed bars → AUC degrades\n"
            "  5. WITHIN_SESSION_PERMUTE – within-session permutation\n\n"
            "Results saved to research/reports/leakage_test_results.csv.\n"
            "Exits with code 1 if any test FAILs.\n"
        ),
    )
    lc.add_argument("--horizon", type=int, default=6,
                    help="Horizon in bars (default: 6)")

    return p


# ── entry point ───────────────────────────────────────────────────────────────

def main():
    parser = _build_parser()
    args   = parser.parse_args()

    _cmd_map = {
        "backfill":      cmd_backfill,
        "train":         cmd_train,
        "evaluate":      cmd_evaluate,
        "replay":        cmd_replay,
        "leakage-check": cmd_leakage_check,
        "pit-replay":    cmd_pit_replay,
    }
    _cmd_map[args.cmd](args)


if __name__ == "__main__":
    main()
