"""
paper_trader.py
───────────────
Paper-trading policy for the SPY AI research experiment.

Policy
──────
  Long  : enter when P(up) > long_threshold  → buy  close[t], exit close[t+H]
  Short : enter when P(up) < short_threshold → sell close[t], cover close[t+H]
  Flat  : all other bars

No pyramiding: signals while in a trade are skipped.

Transaction costs (one-way, basis points)
──────────────────────────────────────────
  spread_bp    : estimated half bid-ask spread (default 0.5)
  commission_bp: exchange + broker commission  (default 0.5)
  slippage_bp  : market impact / slippage      (default 0.5)
  Total one-way: 1.5 bp  (round-trip: 3 bp)

Output
──────
  trades DataFrame     – one row per closed trade
  summary dict         – aggregate metrics
  tod_breakdown        – per time-of-day bucket (printed + optionally saved)

CSV (when report_dir is given)
──────────────────────────────
  paper_trades.csv
  paper_summary.csv
  tod_breakdown.csv
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.experiment import HORIZON_BARS, PAPER_COST_BP

logger = logging.getLogger(__name__)


# ── time-of-day buckets ───────────────────────────────────────────────────────

def _tod_bucket(ts: pd.Timestamp) -> str:
    minutes = ts.hour * 60 + ts.minute
    if minutes < 10 * 60:           return "09:30-10:00  open"
    if minutes < 11 * 60 + 30:      return "10:00-11:30"
    if minutes < 13 * 60 + 30:      return "11:30-13:30  lunch"
    if minutes < 15 * 60:           return "13:30-15:00"
    return                                  "15:00-16:00  power hour"


# ── core simulation ───────────────────────────────────────────────────────────

def run_paper_policy(
    df_raw: pd.DataFrame,
    oos_dir_proba: np.ndarray,
    oos_index: pd.DatetimeIndex,
    horizon_bars: int    = HORIZON_BARS,
    long_threshold: float  = 0.55,
    short_threshold: float = 0.45,
    spread_bp: float       = 0.5,
    commission_bp: float   = 0.5,
    slippage_bp: float     = 0.5,
    report_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Simulate paper trades and return (trades_df, summary_dict).

    Parameters
    ----------
    df_raw          : full OHLCV bars (used to look up exit prices)
    oos_dir_proba   : OOS predicted P(up), aligned with oos_index
    oos_index       : DatetimeIndex aligned with oos_dir_proba
    horizon_bars    : bars to hold per trade (default 6 → 30 min at 5m)
    long_threshold  : enter long when P(up) > this
    short_threshold : enter short when P(up) < this
    spread_bp       : half bid-ask spread estimate (one-way, bp)
    commission_bp   : commission (one-way, bp)
    slippage_bp     : slippage estimate (one-way, bp)
    report_dir      : if given, save trades + summary CSV files

    Returns
    -------
    (trades_df, summary_dict)
    """
    total_cost_bp = spread_bp + commission_bp + slippage_bp
    cost_frac     = total_cost_bp / 10_000.0

    close_map  = df_raw["close"].to_dict()
    all_index  = list(df_raw.index)
    idx_to_pos = {ts: i for i, ts in enumerate(all_index)}

    signals    = pd.Series(oos_dir_proba, index=oos_index)
    trades     = []
    in_trade   = False
    exit_time  = None

    for ts, prob in signals.items():
        if ts not in idx_to_pos:
            continue
        pos = idx_to_pos[ts]

        if in_trade and ts >= exit_time:
            in_trade = False
        if in_trade:
            continue

        if prob > long_threshold:
            direction = "long"
        elif prob < short_threshold:
            direction = "short"
        else:
            continue

        entry_price = close_map.get(ts)
        if entry_price is None or entry_price <= 0:
            continue

        exit_pos = pos + horizon_bars
        if exit_pos >= len(all_index):
            continue

        exit_ts    = all_index[exit_pos]
        exit_price = close_map.get(exit_ts)
        if exit_price is None or exit_price <= 0:
            continue

        gross_ret = (
            (exit_price - entry_price) / entry_price if direction == "long"
            else (entry_price - exit_price) / entry_price
        )
        net_ret = gross_ret - 2 * cost_frac  # entry + exit cost

        trades.append({
            "entry_time":  ts,
            "exit_time":   exit_ts,
            "direction":   direction,
            "entry_price": round(float(entry_price), 4),
            "exit_price":  round(float(exit_price),  4),
            "prob":        round(float(prob), 4),
            "gross_ret":   round(float(gross_ret), 6),
            "net_ret":     round(float(net_ret),   6),
            "tod_bucket":  _tod_bucket(ts),
        })

        in_trade  = True
        exit_time = exit_ts

    if not trades:
        logger.warning("No trades generated. Try lowering --threshold.")
        return pd.DataFrame(), {}

    df_trades = pd.DataFrame(trades)
    summary   = _build_summary(df_trades, total_cost_bp)
    tod_summary = _build_tod_summary(df_trades)

    logger.info("Paper-trading summary:")
    for k, v in summary.items():
        logger.info("  %-25s %s", k + ":", v)

    logger.info("Time-of-day breakdown:\n%s", tod_summary.to_string())

    if report_dir:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        df_trades.to_csv(report_dir / "paper_trades.csv",   index=False)
        pd.DataFrame([summary]).to_csv(report_dir / "paper_summary.csv", index=False)
        tod_summary.to_csv(report_dir / "tod_breakdown.csv")
        logger.info("Paper-trading results → %s", report_dir)

    return df_trades, summary


def _build_summary(df: pd.DataFrame, total_cost_bp: float) -> dict:
    n_trades = len(df)
    n_long   = int((df["direction"] == "long").sum())
    n_short  = int((df["direction"] == "short").sum())

    total_ret = float(df["net_ret"].sum())
    win_rate  = float((df["net_ret"] > 0).mean())
    avg_pnl   = float(df["net_ret"].mean())

    # Annualised return (simple calendar-day approximation)
    span_days = max(1, (df["exit_time"].iloc[-1] - df["entry_time"].iloc[0]).days)
    ann_factor = 252.0 / max(span_days * (5 / 7), 1)
    ann_ret    = float((1 + total_ret) ** ann_factor - 1)

    # Sharpe (annualised, treating each trade as one period)
    ret_std = float(df["net_ret"].std())
    if ret_std > 0 and n_trades > 1:
        daily_trades = n_trades / max(span_days * (5 / 7), 1)
        sharpe = float(avg_pnl / ret_std * np.sqrt(252 * daily_trades))
    else:
        sharpe = 0.0

    # Max drawdown on cumulative equity curve
    equity = (1 + df["net_ret"]).cumprod()
    peak   = equity.cummax()
    max_dd = float(((equity - peak) / peak).min())

    return {
        "n_trades":          n_trades,
        "n_long":            n_long,
        "n_short":           n_short,
        "total_net_return":  round(total_ret,  4),
        "annualised_return": round(ann_ret,    4),
        "sharpe_ratio":      round(sharpe,     3),
        "max_drawdown":      round(max_dd,     4),
        "win_rate":          round(win_rate,   4),
        "avg_net_pnl_bp":    round(avg_pnl * 10_000, 2),
        "cost_per_trade_bp": round(2 * total_cost_bp, 2),
    }


def _build_tod_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("tod_bucket")
        .agg(
            n_trades=("net_ret", "count"),
            win_rate=("net_ret", lambda x: float((x > 0).mean())),
            avg_pnl_bp=("net_ret", lambda x: float(x.mean()) * 10_000),
        )
        .round({"win_rate": 3, "avg_pnl_bp": 2})
    )
