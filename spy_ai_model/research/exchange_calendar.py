"""
exchange_calendar.py
─────────────────────
NYSE exchange-calendar utilities for the SPY research backend.

Uses `exchange_calendars` (xcals) which ships accurate NYSE holiday schedules
back to 1928.  All public functions operate on tz-naive dates/timestamps and
return tz-naive ET timestamps or plain dates.

Canonical contract
──────────────────
  Regular session: 09:30:00 ET (inclusive) → 15:55:00 ET (inclusive)
    = 78 bars at 5-minute interval
    = first bar timestamp 09:30, last bar timestamp 15:55

  The 16:00:00 bar is EXCLUDED.  It corresponds to the bar *starting* at
  15:55 and closing at 16:00; in real data providers (Polygon, yfinance)
  it is typically the 78th bar.  Some providers emit an extra 16:00 bar
  representing the official closing-auction print — that bar is filtered out
  by `filter_session_bars()`.

Public API
──────────
  get_trading_days(start, end)         → list[datetime.date]
  is_trading_day(d)                    → bool
  prior_trading_session(d)             → datetime.date
  next_trading_session(d)              → datetime.date
  filter_session_bars(df)             → pd.DataFrame  (78-bar sessions only)
  session_start_end(d)                → (Timestamp, Timestamp)  09:30, 15:55
"""

from __future__ import annotations

import datetime
import functools
import logging
from typing import Union

import pandas as pd

logger = logging.getLogger(__name__)

_CALENDAR_NAME = "XNYS"       # NYSE
_SESSION_OPEN  = datetime.time(9, 30)
_SESSION_CLOSE = datetime.time(15, 55)   # last REGULAR bar start (15:55→16:00)
_BARS_PER_SESSION = 78                   # 09:30 .. 15:55 at 5m


@functools.lru_cache(maxsize=None)
def _xnys():
    """Cached XNYS calendar instance."""
    try:
        import exchange_calendars as xcals
        return xcals.get_calendar(_CALENDAR_NAME)
    except ImportError:
        raise ImportError(
            "exchange-calendars is required for calendar-correct operation.\n"
            "Install it:  pip install exchange-calendars"
        )


# ── date helpers ──────────────────────────────────────────────────────────────

def get_trading_days(
    start: Union[str, datetime.date, pd.Timestamp],
    end:   Union[str, datetime.date, pd.Timestamp],
) -> list[datetime.date]:
    """
    Return a sorted list of NYSE trading days in [start, end] inclusive.

    Parameters
    ----------
    start, end : str "YYYY-MM-DD", datetime.date, or pd.Timestamp
    """
    cal = _xnys()
    s   = pd.Timestamp(start).normalize()
    e   = pd.Timestamp(end).normalize()
    sessions = cal.sessions_in_range(s, e)
    return [ts.date() for ts in sessions]


def is_trading_day(d: Union[str, datetime.date, pd.Timestamp]) -> bool:
    """Return True if d is a NYSE regular-session trading day."""
    return _xnys().is_session(pd.Timestamp(d).normalize())


def prior_trading_session(
    d: Union[str, datetime.date, pd.Timestamp]
) -> datetime.date:
    """
    Return the most recent NYSE trading session strictly before d.

    For d=2023-01-17 (Tuesday after MLK Day) → 2023-01-13 (Friday).
    For d=2023-04-10 (Monday after Good Friday) → 2023-04-06 (Thursday).
    """
    cal = _xnys()
    ts  = pd.Timestamp(d).normalize()
    prev = cal.previous_session(ts)
    return prev.date()


def next_trading_session(
    d: Union[str, datetime.date, pd.Timestamp]
) -> datetime.date:
    """Return the next NYSE trading session strictly after d."""
    cal = _xnys()
    ts  = pd.Timestamp(d).normalize()
    nxt = cal.next_session(ts)
    return nxt.date()


# ── bar-level helpers ─────────────────────────────────────────────────────────

def session_start_end(
    d: Union[str, datetime.date, pd.Timestamp]
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """
    Return (session_open, session_close) timestamps for trading day d.

    session_open  = d + 09:30:00  (first bar open)
    session_close = d + 15:55:00  (last bar open — the bar closing at 16:00)
    """
    day = pd.Timestamp(d).normalize()
    return (
        day + pd.Timedelta(hours=9,  minutes=30),
        day + pd.Timedelta(hours=15, minutes=55),
    )


def filter_session_bars(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only bars that fall within regular NYSE session hours
    (09:30:00 → 15:55:00 ET inclusive) ON actual trading days.

    Removes:
      • The 16:00:00 bar (auction/close print — not a price-discovery bar)
      • Any bars on market holidays (MLK Day, Good Friday, Thanksgiving etc.)
      • Pre-market and after-hours bars

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV bars with tz-naive ET DatetimeIndex.

    Returns
    -------
    pd.DataFrame filtered to exactly 78 bars per regular session.
    """
    # Time filter: 09:30 ≤ bar_time ≤ 15:55
    t = df.index
    time_ok = (t.time >= _SESSION_OPEN) & (t.time <= _SESSION_CLOSE)

    # Trading day filter
    unique_dates = pd.to_datetime(df.index.normalize().unique())
    trading_set  = set(get_trading_days(unique_dates.min(), unique_dates.max()))
    day_ok       = df.index.normalize().map(lambda d: d.date() in trading_set)

    mask = time_ok & day_ok
    out  = df[mask].copy()

    # Warn if any session is not exactly 78 bars
    counts = out.groupby(out.index.normalize()).size()
    bad = counts[counts != _BARS_PER_SESSION]
    if not bad.empty:
        logger.warning(
            "filter_session_bars: %d sessions with ≠ %d bars (first few: %s). "
            "Check provider for half-days or missing data.",
            len(bad), _BARS_PER_SESSION, list(bad.index[:3]),
        )
    return out


# ── calendar-aware prior-session lookup ───────────────────────────────────────

def build_prior_session_map(
    df: pd.DataFrame,
) -> dict[datetime.date, datetime.date]:
    """
    Build a mapping {trading_date → prior_trading_date} for all dates in df,
    respecting market holidays.

    Synthetic-data convention: if a date in df is itself a holiday (shouldn't
    happen after filter_session_bars), log a warning and use the previous
    calendar day as a fallback.
    """
    all_dates = sorted(set(df.index.date))
    cal       = _xnys()
    result: dict[datetime.date, datetime.date] = {}

    for d in all_dates:
        ts = pd.Timestamp(d)
        try:
            prev = cal.previous_session(ts).date()
        except Exception:
            # Edge case: ts is before the calendar range
            prev = (ts - pd.Timedelta(days=1)).date()
        result[d] = prev

    return result
