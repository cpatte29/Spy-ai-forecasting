"""
level_tester.py
───────────────
Test price-level reactions for the SPY AI research experiment.

Levels tested
─────────────
  prior_high    – previous session's high
  prior_low     – previous session's low
  prior_close   – previous session's close
  orb_high      – session opening-range high (first 6 bars = 30 min)
  orb_low       – session opening-range low

For each level, an "encounter" is a bar whose close is within
ENCOUNTER_BAND (0.10%) of the level price.  Consecutive encounter bars
within the same session are grouped into one cluster.

Measurements per cluster
────────────────────────
  approach_direction  : +1 approaching from above, −1 from below
  n_bars_in_cluster   : consecutive bars touching the zone
  bounce              : 1 = price rejected (turned away), 0 = broke through
  fwd_return          : return over next HORIZON_BARS bars from cluster exit

Output (CSV when report_dir is given)
──────────────────────────────────────
  level_encounters.csv  – one row per cluster
  level_summary.csv     – aggregate stats per level type
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.experiment import HORIZON_BARS

logger = logging.getLogger(__name__)

ENCOUNTER_BAND = 0.001   # 0.10% of level price
ORB_BARS       = 6       # first 6 bars define the opening range (30 min at 5m)


# ── helpers ───────────────────────────────────────────────────────────────────

def _session_levels(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Compute prior-session and opening-range levels for every bar.

    Returns a DataFrame aligned with df_raw.index with columns:
        prior_high, prior_low, prior_close, orb_high, orb_low
    NaN for the first session and ORB columns before the ORB window closes.
    """
    out = pd.DataFrame(
        np.nan,
        index=df_raw.index,
        columns=["prior_high", "prior_low", "prior_close", "orb_high", "orb_low"],
    )

    dates = sorted({d for d in df_raw.index.date})
    prev_high = prev_low = prev_close = None

    for date in dates:
        mask    = df_raw.index.date == date
        session = df_raw.loc[mask]
        if session.empty:
            continue

        # Fill prior-session levels for every bar of this session
        if prev_high is not None:
            out.loc[mask, "prior_high"]  = prev_high
            out.loc[mask, "prior_low"]   = prev_low
            out.loc[mask, "prior_close"] = prev_close

        # Opening range: levels only valid after the ORB window closes
        n_orb = min(ORB_BARS, len(session))
        if len(session) > n_orb:
            orb_h = session["high"].iloc[:n_orb].max()
            orb_l = session["low"].iloc[:n_orb].min()
            post_orb_idx = session.index[n_orb:]
            out.loc[post_orb_idx, "orb_high"] = orb_h
            out.loc[post_orb_idx, "orb_low"]  = orb_l

        prev_high  = session["high"].max()
        prev_low   = session["low"].min()
        prev_close = session["close"].iloc[-1]

    return out


def _encounter_clusters(
    close: pd.Series,
    level: pd.Series,
    level_col: str,
    horizon_bars: int,
) -> pd.DataFrame:
    """
    Find encounter clusters for one level type and return a row-per-cluster DataFrame.
    """
    valid   = level.notna()
    dist    = (close - level).abs() / level
    enc_arr = (dist <= ENCOUNTER_BAND) & valid

    rows = []
    n    = len(close)
    i    = 0

    while i < n:
        if not enc_arr.iloc[i]:
            i += 1
            continue

        # Collect all consecutive encounter bars
        j = i
        while j < n and enc_arr.iloc[j]:
            j += 1
        # cluster: indices [i, j)

        last_i = j - 1

        # Need at least horizon_bars bars after the cluster to measure fwd return
        if last_i + horizon_bars >= n:
            i = j
            continue

        lvl_price = level.iloc[i]

        # Approach direction: price side just before the cluster
        if i > 0:
            pre_close = close.iloc[i - 1]
            approach  = 1 if pre_close > lvl_price else -1
        else:
            approach = 0

        # Bounce: did price move AWAY from the level immediately after the cluster?
        post_close   = close.iloc[last_i + 1]
        entry_close  = close.iloc[last_i]
        if approach == 1:        # came from above → bounce = returned up
            bounce = 1 if post_close >= entry_close else 0
        elif approach == -1:     # came from below → bounce = turned back down (rejection)
            bounce = 1 if post_close <= entry_close else 0
        else:
            bounce = 0

        # Forward return over horizon_bars bars
        fwd_close = close.iloc[last_i + horizon_bars]
        fwd_ret   = (fwd_close - entry_close) / entry_close

        rows.append({
            "date":               close.index[i].date(),
            "level_type":         level_col,
            "level_price":        round(float(lvl_price), 4),
            "cluster_start":      close.index[i],
            "cluster_end":        close.index[last_i],
            "n_bars_in_cluster":  j - i,
            "approach_direction": approach,
            "bounce":             bounce,
            "fwd_return":         round(float(fwd_ret), 6),
        })
        i = j

    return pd.DataFrame(rows)


# ── public API ────────────────────────────────────────────────────────────────

def run_level_reactions(
    df_raw: pd.DataFrame,
    horizon_bars: int = HORIZON_BARS,
    report_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Test all price-level reactions and return (encounter_df, summary_df).

    Parameters
    ----------
    df_raw       : OHLCV bars, tz-naive ET index sorted ascending.
    horizon_bars : bars ahead to measure the forward return.
    report_dir   : if given, write level_encounters.csv and level_summary.csv.

    Returns
    -------
    (encounter_df, summary_df)
        encounter_df : one row per cluster
        summary_df   : aggregate stats per level type
    """
    logger.info("Computing session levels for %d bars …", len(df_raw))
    levels_df = _session_levels(df_raw)
    close     = df_raw["close"]

    all_encounters = []
    for col in ["prior_high", "prior_low", "prior_close", "orb_high", "orb_low"]:
        df_enc = _encounter_clusters(close, levels_df[col], col, horizon_bars)
        if not df_enc.empty:
            all_encounters.append(df_enc)
            logger.info("  %-15s : %d clusters", col, len(df_enc))

    if not all_encounters:
        logger.warning("No encounters found in this dataset.")
        return pd.DataFrame(), pd.DataFrame()

    encounter_df = pd.concat(all_encounters, ignore_index=True)

    # Aggregate summary per level type
    def _bullish_pct(x):
        return float((x > 0).mean())

    summary = (
        encounter_df.groupby("level_type")
        .agg(
            n_encounters     = ("bounce",     "count"),
            bounce_rate      = ("bounce",     "mean"),
            mean_fwd_return  = ("fwd_return", "mean"),
            bullish_bounce_pct = ("fwd_return", _bullish_pct),
            mean_cluster_size= ("n_bars_in_cluster", "mean"),
        )
        .round(4)
        .reset_index()
    )

    logger.info("Level encounter summary:\n%s", summary.to_string(index=False))

    if report_dir:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        encounter_df.to_csv(report_dir / "level_encounters.csv", index=False)
        summary.to_csv(report_dir / "level_summary.csv", index=False)
        logger.info("Level analysis saved → %s", report_dir)

    return encounter_df, summary
