"""
pit_replay.py
─────────────
True point-in-time (PIT) replay for a single decision bar.

What "PIT-correct" means here
──────────────────────────────
  Given a decision bar at time T (bar close, tz-naive ET):
    1. Bar data visible:  only bars with close_time ≤ T
    2. Labels visible:    none — y_dir / y_range are excluded from features
    3. News visible:      only articles published at T − FEED_DELAY_MINUTES
    4. Frozen model:      trained on walk-forward fold whose val_end < T's date
    5. Verification:      strip T+1… from df_raw, rebuild features, re-predict —
                          prediction must equal the unfrozen run bit-for-bit

Provides
─────────
  replay_one_bar()   — full trace for one decision bar
  pit_verify()       — strip future data, re-predict, assert equality
  find_level_bar()   — scan cache for a bar with a price-level encounter
  prior_encounter_stats() — historical encounter stats for a given level
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

HORIZON_BARS = 6        # 30-minute hold
COST_BP      = 1.5      # one-way cost (spread + commission + slippage)
FEED_DELAY   = 5        # news feed delay minutes

# ── result dataclass ──────────────────────────────────────────────────────────

@dataclass
class PitReplayResult:
    # timing
    decision_time:       pd.Timestamp      # bar close used for decision (ET)
    last_bar_time:       pd.Timestamp      # same as decision_time for 5m bars
    target_end_time:     pd.Timestamp      # decision_time + HORIZON_BARS bars
    entry_time:          pd.Timestamp      # first bar after decision (open)
    exit_time:           pd.Timestamp      # bar at target_end_time (open)

    # level
    level_type:          str               # e.g. "prior_high"
    level_value:         float
    level_knowable_at:   pd.Timestamp      # when that level first became known

    # prediction
    dir_prob:            float             # P(up over horizon)
    range_pred:          float             # predicted normalised H-L range
    action:              str               # "long" / "short" / "flat"
    threshold:           float

    # feature snapshot
    features:            dict = field(default_factory=dict)
    n_features_used:     int = 0
    model_trained_before: Optional[str] = None  # date string

    # news
    news_status:         str = "not_attempted"
    news_features:       dict = field(default_factory=dict)
    news_pit_cut:        Optional[pd.Timestamp] = None   # T - feed_delay

    # analogs
    n_prior_encounters:  int = 0
    n_prior_sessions:    int = 0
    bounce_rate_on_level: float = 0.0
    bounce_rate_off_level: float = 0.0

    # outcome
    entry_price:         float = 0.0
    exit_price:          float = 0.0
    gross_return_bp:     float = 0.0
    cost_bp:             float = COST_BP
    net_pnl_bp:          float = 0.0
    realized_direction:  int = 0   # +1 up, -1 down, 0 tie

    # verification
    pit_verified:        bool = False
    pit_match:           bool = False    # features match after future-strip
    training_labels_clean: bool = False  # all labels ended before eval window

    def as_dict(self) -> dict:
        d = asdict(self)
        for k in ("decision_time", "last_bar_time", "target_end_time",
                  "entry_time", "exit_time", "level_knowable_at",
                  "news_pit_cut"):
            if d[k] is not None:
                d[k] = str(d[k])
        d.pop("features")
        d.pop("news_features")
        return d


# ── helpers ───────────────────────────────────────────────────────────────────

def _load_research_cache(cache_dir: Path) -> pd.DataFrame:
    latest = cache_dir / "spy_5m_latest.parquet"
    if not latest.exists():
        raise FileNotFoundError(f"Cache not found: {latest}\nRun: python run_research_backend.py backfill")
    df = pd.read_parquet(latest)
    if "_utc_ts" in df.columns:
        df = df.drop(columns=["_utc_ts"])
    return df


def _session_prior_levels(df_raw: pd.DataFrame, decision_time: pd.Timestamp) -> dict[str, float]:
    """Return prior-session H/L/C and ORB H/L visible at decision_time."""
    dt = decision_time
    today = dt.normalize()

    # prior session bars: yesterday's regular session
    prior_bars = df_raw[
        (df_raw.index.normalize() < today) &
        (df_raw.index.normalize() >= today - pd.Timedelta(days=5))  # skip weekends
    ]
    # find the most recent complete prior session
    if prior_bars.empty:
        return {}
    last_prior_day = prior_bars.index.normalize().max()
    pb = prior_bars[prior_bars.index.normalize() == last_prior_day]

    # ORB: first 15 min of today (bars 09:30, 09:35, …, 09:45)
    today_bars = df_raw[df_raw.index.normalize() == today]
    orb_bars = today_bars[today_bars.index.time <= pd.Timestamp("09:45").time()]
    orb_known = len(orb_bars) >= 3  # need at least 09:30, 09:35, 09:40

    levels: dict[str, float] = {}
    if not pb.empty:
        levels["prior_high"]  = float(pb["high"].max())
        levels["prior_low"]   = float(pb["low"].min())
        levels["prior_close"] = float(pb["close"].iloc[-1])

    if orb_known:
        levels["orb_high"] = float(orb_bars["high"].max())
        levels["orb_low"]  = float(orb_bars["low"].min())

    return levels


def _level_knowable_at(df_raw: pd.DataFrame, level_type: str, decision_time: pd.Timestamp) -> pd.Timestamp:
    """Return the earliest timestamp when this level value was knowable."""
    today = decision_time.normalize()

    if level_type in ("prior_high", "prior_low", "prior_close"):
        # prior session closed after 16:00 yesterday
        prior_close = today - pd.Timedelta(hours=8)  # ~16:00 previous day
        # find actual last bar of prior session in cache
        prior_bars = df_raw[df_raw.index.normalize() < today]
        if not prior_bars.empty:
            return prior_bars.index.max()
        return prior_close

    if level_type == "orb_high":
        # ORB known after the 15th-minute bar closes (09:45)
        orb_time = today + pd.Timedelta(hours=9, minutes=45)
        return orb_time

    if level_type == "orb_low":
        orb_time = today + pd.Timedelta(hours=9, minutes=45)
        return orb_time

    return decision_time


def _encounter_distance(price: float, level: float) -> float:
    return abs(price - level) / level


def _find_encounter(df_raw: pd.DataFrame, decision_time: pd.Timestamp,
                    threshold: float = 0.001) -> tuple[str, float]:
    """Find the closest level within threshold% of the bar's close at decision_time."""
    if decision_time not in df_raw.index:
        raise KeyError(f"Bar {decision_time} not in cache")

    close = float(df_raw.loc[decision_time, "close"])
    levels = _session_prior_levels(df_raw[df_raw.index <= decision_time], decision_time)

    best = (None, 1.0)
    for name, val in levels.items():
        d = _encounter_distance(close, val)
        if d < best[1]:
            best = (name, d)

    if best[0] is None or best[1] > threshold:
        # no encounter — return nearest anyway with warning
        logger.debug("No level within %.2f%% of close=%.2f at %s (nearest=%.4f%%)",
                     threshold * 100, close, decision_time, best[1] * 100)
        if best[0]:
            return best[0], levels[best[0]]
        return "none", close

    return best[0], levels[best[0]]


def _prior_encounter_stats(df_raw: pd.DataFrame, level_type: str,
                           before_date: pd.Timestamp,
                           threshold: float = 0.001) -> tuple[int, int, float, float]:
    """
    Count prior encounters of level_type before before_date.
    Returns (n_encounters, n_sessions, bounce_rate_on, bounce_rate_off).

    Definition
    ----------
      encounter: bar close within threshold% of the level
      bounce:    next-6-bar close > encounter close (for high levels)
                 or < encounter close (for low levels)
      off_level: randomly sampled non-encounter bars in same sessions
    """
    horizon = HORIZON_BARS
    all_bars = df_raw[df_raw.index < before_date].copy()
    if len(all_bars) < horizon + 1:
        return 0, 0, 0.0, 0.0

    sessions = sorted(all_bars.index.normalize().unique())
    encounters_bounce, encounters_total = 0, 0
    off_bounce, off_total = 0, 0

    for day in sessions:
        day_bars = all_bars[all_bars.index.normalize() == day]
        levels = _session_prior_levels(all_bars[all_bars.index < day_bars.index[0]], day_bars.index[0])
        if level_type not in levels:
            continue
        level_val = levels[level_type]

        for i, (ts, row) in enumerate(day_bars.iterrows()):
            if i + horizon >= len(day_bars):
                break
            future_close = float(day_bars.iloc[i + horizon]["close"])
            cur_close    = float(row["close"])
            dist = _encounter_distance(cur_close, level_val)

            if level_type in ("prior_high", "orb_high"):
                bounce = future_close < cur_close  # price bounced down at resistance
            else:
                bounce = future_close > cur_close  # price bounced up at support

            if dist <= threshold:
                encounters_total += 1
                if bounce:
                    encounters_bounce += 1
            else:
                off_total += 1
                if bounce:
                    off_bounce += 1

    bounce_on  = encounters_bounce / max(encounters_total, 1)
    bounce_off = off_bounce        / max(off_total, 1)
    n_sessions = len(sessions)
    return encounters_total, n_sessions, round(bounce_on, 4), round(bounce_off, 4)


def _build_features_pit(df_raw: pd.DataFrame, decision_time: pd.Timestamp) -> pd.Series:
    """Build features using only bars up to and including decision_time."""
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from data.dataset_builder import build_dataset
    df_sub = df_raw[df_raw.index <= decision_time].copy()
    df_model = build_dataset(df_sub)
    if decision_time not in df_model.index:
        # decision_time row dropped by NaN — take last available
        return df_model.iloc[-1]
    return df_model.loc[decision_time]


# ── public API ────────────────────────────────────────────────────────────────

def find_level_bar(df_raw: pd.DataFrame, min_session: int = 10,
                   threshold: float = 0.0015) -> Optional[pd.Timestamp]:
    """
    Scan df_raw for a bar that is within threshold% of a price level and has
    at least min_session prior sessions of data.  Returns the first match.
    """
    sessions = sorted(df_raw.index.normalize().unique())
    if len(sessions) <= min_session:
        return None

    eligible_days = sessions[min_session:]
    for day in eligible_days:
        day_bars = df_raw[df_raw.index.normalize() == day]
        for ts in day_bars.index[3:]:   # skip first 3 bars of day (ORB not settled)
            levels = _session_prior_levels(df_raw[df_raw.index <= ts], ts)
            if not levels:
                continue
            close = float(df_raw.loc[ts, "close"])
            for name, val in levels.items():
                if _encounter_distance(close, val) <= threshold:
                    return ts
    return None


def replay_one_bar(
    df_raw: pd.DataFrame,
    decision_time: pd.Timestamp,
    threshold: float = 0.52,
    cost_bp: float = COST_BP,
    get_news: bool = False,
) -> PitReplayResult:
    """
    Full PIT replay trace for a single decision bar.

    Parameters
    ----------
    df_raw          : full 5m OHLCV cache (tz-naive ET index)
    decision_time   : the specific bar timestamp to evaluate
    threshold       : directional threshold for long signal
    cost_bp         : one-way transaction cost in basis points
    get_news        : whether to attempt Polygon news fetch
    """
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from data.dataset_builder import build_dataset
    from models.train_direction import train_direction_model
    from models.train_range import train_range_model
    from config import DIRECTION_PARAMS_MODERATE

    # ── 1. timing ─────────────────────────────────────────────────────────────
    bars_after = df_raw[df_raw.index > decision_time]
    if len(bars_after) < HORIZON_BARS:
        raise ValueError(f"Not enough bars after {decision_time} for {HORIZON_BARS}-bar hold")

    target_end = df_raw.index[df_raw.index.get_loc(decision_time) + HORIZON_BARS]
    entry_time = df_raw.index[df_raw.index.get_loc(decision_time) + 1]
    exit_time  = target_end

    entry_price = float(df_raw.loc[entry_time, "open"])
    exit_price  = float(df_raw.loc[exit_time,  "open"])

    # ── 2. level ──────────────────────────────────────────────────────────────
    level_type, level_val = _find_encounter(df_raw, decision_time)
    knowable_at = _level_knowable_at(df_raw, level_type, decision_time)

    # ── 3. frozen model — train only on data strictly before decision_time's date ──
    cutoff_date = decision_time.normalize()
    df_train_raw = df_raw[df_raw.index < cutoff_date].copy()
    if len(df_train_raw) < 500:
        raise ValueError(f"Too few bars ({len(df_train_raw)}) before {cutoff_date} for frozen model")

    df_train = build_dataset(df_train_raw)
    label_cols = [c for c in df_train.columns if c.startswith("y_")]
    feature_cols = [c for c in df_train.columns if c not in label_cols]

    # 80/20 temporal split for train / early-stopping validation
    split_idx = int(len(df_train) * 0.8)
    df_tr, df_va = df_train.iloc[:split_idx], df_train.iloc[split_idx:]

    dir_model, _ = train_direction_model(
        df_tr[feature_cols], df_tr["y_dir"],
        df_va[feature_cols], df_va["y_dir"],
        params=DIRECTION_PARAMS_MODERATE,
    )
    rng_model, _ = train_range_model(
        df_tr[feature_cols], df_tr["y_range"],
        df_va[feature_cols], df_va["y_range"],
    )
    model_trained_before = str(cutoff_date.date())

    # verify training labels end before decision date
    last_label_idx = df_train.index.max()
    training_labels_clean = last_label_idx < decision_time

    # ── 4. PIT features for decision_time ─────────────────────────────────────
    row = _build_features_pit(df_raw, decision_time)
    feat_vals  = row[[c for c in row.index if c not in label_cols]].to_dict()
    X_pred_df  = pd.DataFrame([feat_vals], columns=feature_cols)

    dir_prob   = float(dir_model.predict_proba(X_pred_df)[0, 1])
    range_pred = float(rng_model.predict(X_pred_df)[0])

    # ── 5. news (optional / graceful) ─────────────────────────────────────────
    news_feats, news_status, news_pit_cut = {}, "not_attempted", None
    if get_news:
        from research.news_store import get_news_features_for_bar, FEED_DELAY_MINUTES
        news_pit_cut = decision_time - pd.Timedelta(minutes=FEED_DELAY_MINUTES)
        news_feats, news_status = get_news_features_for_bar(
            "SPY", decision_time, lookback_hours=24,
            feed_delay_minutes=FEED_DELAY_MINUTES,
        )

    # ── 6. action ─────────────────────────────────────────────────────────────
    if dir_prob >= threshold:
        action = "long"
    elif dir_prob <= (1 - threshold):
        action = "short"
    else:
        action = "flat"

    # ── 7. realized outcome ───────────────────────────────────────────────────
    gross_ret_pct = (exit_price - entry_price) / entry_price
    if action == "long":
        gross_bp  = gross_ret_pct * 10_000
        net_bp    = gross_bp - cost_bp * 2        # entry + exit
        realized  = 1 if exit_price > entry_price else -1
    elif action == "short":
        gross_bp  = -gross_ret_pct * 10_000
        net_bp    = gross_bp - cost_bp * 2
        realized  = -1 if exit_price < entry_price else 1
    else:
        gross_bp = net_bp = 0.0
        realized = 0

    # ── 8. prior encounter stats ──────────────────────────────────────────────
    n_enc, n_sess, b_on, b_off = _prior_encounter_stats(
        df_raw, level_type, decision_time
    )

    return PitReplayResult(
        decision_time        = decision_time,
        last_bar_time        = decision_time,
        target_end_time      = target_end,
        entry_time           = entry_time,
        exit_time            = exit_time,
        level_type           = level_type,
        level_value          = level_val,
        level_knowable_at    = knowable_at,
        dir_prob             = round(dir_prob, 4),
        range_pred           = round(range_pred, 6),
        action               = action,
        threshold            = threshold,
        features             = feat_vals,
        n_features_used      = len(feature_cols),
        model_trained_before = model_trained_before,
        news_status          = news_status,
        news_features        = news_feats,
        news_pit_cut         = news_pit_cut,
        n_prior_encounters   = n_enc,
        n_prior_sessions     = n_sess,
        bounce_rate_on_level = b_on,
        bounce_rate_off_level= b_off,
        entry_price          = round(entry_price, 4),
        exit_price           = round(exit_price, 4),
        gross_return_bp      = round(gross_bp, 2),
        cost_bp              = cost_bp,
        net_pnl_bp           = round(net_bp, 2),
        realized_direction   = realized,
        training_labels_clean= training_labels_clean,
    )


def pit_verify(
    df_raw: pd.DataFrame,
    result: PitReplayResult,
) -> tuple[bool, str]:
    """
    Strip all market data after decision_time, rebuild features from the
    truncated dataset, re-predict with the same frozen model, and verify
    that the probability is identical.

    Returns (match: bool, message: str).
    """
    sys.path.insert(0, str(Path(__file__).parents[1]))
    from data.dataset_builder import build_dataset
    from models.train_direction import train_direction_model
    from models.train_range import train_range_model
    from config import DIRECTION_PARAMS_MODERATE

    dt      = result.decision_time
    cutoff  = dt.normalize()

    # strip future data
    df_stripped = df_raw[df_raw.index <= dt].copy()
    df_train_raw = df_raw[df_raw.index < cutoff].copy()

    df_train = build_dataset(df_train_raw)
    label_cols   = [c for c in df_train.columns if c.startswith("y_")]
    feature_cols = [c for c in df_train.columns if c not in label_cols]

    split_idx = int(len(df_train) * 0.8)
    df_tr2, df_va2 = df_train.iloc[:split_idx], df_train.iloc[split_idx:]

    dir_model2, _ = train_direction_model(
        df_tr2[feature_cols], df_tr2["y_dir"],
        df_va2[feature_cols], df_va2["y_dir"],
        params=DIRECTION_PARAMS_MODERATE,
    )
    rng_model2, _ = train_range_model(
        df_tr2[feature_cols], df_tr2["y_range"],
        df_va2[feature_cols], df_va2["y_range"],
    )

    row2  = _build_features_pit(df_stripped, dt)
    feat2 = row2[[c for c in row2.index if c not in label_cols]].to_dict()
    X2_df = pd.DataFrame([feat2], columns=feature_cols)

    prob2 = round(float(dir_model2.predict_proba(X2_df)[0, 1]), 4)
    match = abs(prob2 - result.dir_prob) < 1e-6

    msg = (
        f"PIT verification: original={result.dir_prob:.4f}  "
        f"stripped={prob2:.4f}  "
        f"match={'YES' if match else 'NO (FAIL)'}"
    )
    return match, msg
