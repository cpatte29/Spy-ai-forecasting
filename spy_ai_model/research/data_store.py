"""
data_store.py
─────────────
Backfill, cache and load SPY 5-minute bars for the research experiment.

Cache layout
─────────────
research/cache/
    spy_5m_YYYYMMDD_YYYYMMDD.parquet   ← raw bars, with _utc_ts column
    spy_5m_latest.parquet              ← copy of the most recent backfill

The working index is always tz-naive ET; _utc_ts stores the original
UTC timestamp for auditability (stripped before returning to callers).

Usage
─────
    from research.data_store import backfill, load_cached, describe_cache

    df_raw = backfill(days=90)   # download + cache (requires POLYGON_API_KEY or yfinance)
    df_raw = load_cached()       # load from cache
    info   = describe_cache()    # summary dict

⚠️  For Polygon: export POLYGON_API_KEY=<your_key>
    Never hardcode or commit your API key.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data.data_loader import load_bars

logger = logging.getLogger(__name__)

_DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "research" / "cache"
_MIN_SESSION_BARS = 60  # flag sessions with fewer than this as partial (< 60/78 bars)


def backfill(
    days: int = 90,
    start: Optional[str] = None,
    end: Optional[str] = None,
    cache_dir: Optional[Path] = None,
    provider: str = "auto",
) -> pd.DataFrame:
    """
    Download SPY 5m bars and cache them to Parquet.

    Parameters
    ----------
    days       : lookback calendar days (used only when start/end are not given)
    start      : "YYYY-MM-DD" start date (optional)
    end        : "YYYY-MM-DD" end date (optional)
    cache_dir  : directory to write the cache (default: research/cache/)
    provider   : "auto", "polygon", or "yfinance"

    Returns
    -------
    pd.DataFrame – raw OHLCV bars, tz-naive ET index.

    ⚠️  Polygon requires POLYGON_API_KEY in the environment.
    """
    cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Backfill: fetching SPY 5m bars (days=%d, provider=%s) …", days, provider)

    # Build period string or pass start/end directly
    if start is None and end is None:
        period = f"{days}d"
        df_raw = load_bars(symbol="SPY", interval="5m", period=period, provider=provider)
    else:
        df_raw = load_bars(symbol="SPY", interval="5m", start=start, end=end, provider=provider)

    # Audit column: UTC timestamp (index is kept as tz-naive ET)
    df_cache = df_raw.copy()
    df_cache["_utc_ts"] = (
        df_raw.index
        .tz_localize("America/New_York", ambiguous="infer", nonexistent="NaT")
        .tz_convert("UTC")
        .tz_localize(None)
    )

    # Warn on partial sessions
    session_counts = df_raw.groupby(df_raw.index.date).size()
    partial = session_counts[session_counts < _MIN_SESSION_BARS]
    if not partial.empty:
        logger.warning(
            "Partial sessions detected (%d sessions with <%d bars). "
            "First few: %s",
            len(partial), _MIN_SESSION_BARS, list(partial.index[:5]),
        )

    # Named cache file
    d_start = df_raw.index[0].strftime("%Y%m%d")
    d_end   = df_raw.index[-1].strftime("%Y%m%d")
    cache_path = cache_dir / f"spy_5m_{d_start}_{d_end}.parquet"
    df_cache.to_parquet(cache_path)

    # Keep a stable "latest" pointer for other commands
    latest_path = cache_dir / "spy_5m_latest.parquet"
    df_cache.to_parquet(latest_path)

    logger.info(
        "Cached %d bars (%s → %s) → %s",
        len(df_raw), df_raw.index[0].date(), df_raw.index[-1].date(), cache_path,
    )
    return df_raw   # return without _utc_ts column


def load_cached(cache_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Load bars from the latest cache file.

    Returns
    -------
    pd.DataFrame – raw OHLCV, tz-naive ET index (without _utc_ts column).

    Raises
    ------
    FileNotFoundError if no cache exists. Run backfill first.
    """
    cache_dir  = Path(cache_dir) if cache_dir else _DEFAULT_CACHE
    latest     = cache_dir / "spy_5m_latest.parquet"
    if not latest.exists():
        raise FileNotFoundError(
            f"No cache found at {latest}.\n"
            "Run backfill first:\n"
            "  python run_research_backend.py backfill --days 90\n"
            "  ⚠️  Set POLYGON_API_KEY for full history."
        )
    df = pd.read_parquet(latest)
    if "_utc_ts" in df.columns:
        df = df.drop(columns=["_utc_ts"])
    return df


def describe_cache(cache_dir: Optional[Path] = None) -> dict:
    """Return a summary dict describing the cached dataset."""
    cache_dir = Path(cache_dir) if cache_dir else _DEFAULT_CACHE
    latest    = cache_dir / "spy_5m_latest.parquet"

    if not latest.exists():
        return {"cached": False, "cache_path": str(latest)}

    df    = pd.read_parquet(latest)
    if "_utc_ts" in df.columns:
        df = df.drop(columns=["_utc_ts"])

    dates  = sorted(set(df.index.date))
    counts = df.groupby(df.index.date).size()
    partial = counts[counts < _MIN_SESSION_BARS]

    return {
        "cached":           True,
        "first_date":       dates[0],
        "last_date":        dates[-1],
        "n_sessions":       len(dates),
        "n_bars":           len(df),
        "partial_sessions": len(partial),
        "cache_path":       str(latest),
    }
