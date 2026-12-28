"""
label_builder.py
────────────────
Constructs forward-looking labels for each bar.

Labels
──────
y_dir   : int   1 if close[t+horizon_dir] > close[t], else 0
y_range : float (max(high[t+1 : t+horizon_range]) - min(low[t+1 : t+horizon_range])) / close[t]

Session-boundary guarantee
──────────────────────────
Both labels are set to NaN whenever the horizon target bar falls into a
DIFFERENT trading session from bar t.  This prevents training labels from
using next-day prices for end-of-session bars.

Specifically: the last min(horizon_dir, horizon_range) bars of every session
receive NaN labels — these bars have no valid same-session label horizon.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import HORIZON_DIR, HORIZON_RANGE


def build_labels(
    df: pd.DataFrame,
    horizon_dir: int | None = None,
    horizon_range: int | None = None,
    # legacy single-horizon shim
    horizon: int | None = None,
) -> pd.DataFrame:
    """
    Parameters
    ----------
    df : pd.DataFrame
        OHLCV bars, DatetimeIndex sorted ascending.  Must contain only
        regular-session bars (call research.exchange_calendar.filter_session_bars
        before passing df here).
    horizon_dir : int or None
        Bars ahead for the direction label.  Defaults to config.HORIZON_DIR.
    horizon_range : int or None
        Bars ahead for the range label.  Defaults to config.HORIZON_RANGE.
    horizon : int or None
        Legacy shorthand – sets both horizons when provided.

    Returns
    -------
    pd.DataFrame with columns y_dir and y_range, same index as df.
    NaN for the last max(horizon_dir, horizon_range) bars of every session.
    """
    if horizon is not None:
        horizon_dir   = horizon_dir   or horizon
        horizon_range = horizon_range or horizon

    h_dir = HORIZON_DIR   if horizon_dir   is None else horizon_dir
    h_rng = HORIZON_RANGE if horizon_range is None else horizon_range

    close = df["close"].values
    high  = df["high"].values
    low   = df["low"].values
    n     = len(df)

    # Pre-compute session ID for each bar (unique integer per calendar date)
    session_id = pd.factorize(df.index.normalize(), sort=True)[0]  # shape (n,)

    y_dir   = np.full(n, np.nan)
    y_range = np.full(n, np.nan)

    for t in range(n - h_dir):
        # Only label bar t if bar t+h_dir is in the SAME session
        if session_id[t + h_dir] == session_id[t]:
            c_t = close[t]
            y_dir[t] = 1.0 if close[t + h_dir] > c_t else 0.0

    for t in range(n - h_rng):
        # All intermediate bars [t+1 .. t+h_rng] must be in the same session
        if session_id[t + h_rng] == session_id[t]:
            c_t = close[t]
            future_high = high[t + 1 : t + h_rng + 1].max()
            future_low  = low[t  + 1 : t + h_rng + 1].min()
            y_range[t]  = (future_high - future_low) / c_t

    return pd.DataFrame(
        {"y_dir": y_dir, "y_range": y_range},
        index=df.index,
    )
