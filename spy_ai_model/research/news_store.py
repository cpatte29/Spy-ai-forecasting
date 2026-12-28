"""
news_store.py
─────────────
Historical news ingestion and point-in-time (PIT) join for SPY AI.

Data source: Polygon.io /v2/reference/news
  Endpoint:  GET /v2/reference/news
  Params:    ticker, published_utc.gte, published_utc.lte, limit
  Auth:      POLYGON_API_KEY env var (Bearer token)

PIT rule
─────────
For a decision at bar-close time T (ET, tz-naive), only articles whose
published_utc < T_utc − FEED_DELAY_MINUTES are considered "known".
This prevents using news that physically could not have reached the trader
at the moment of the decision.

Default FEED_DELAY_MINUTES = 5 (conservative intraday assumption).

News features produced (all scalar, range [0, 1] unless noted)
───────────────────────────────────────────────────────────────
  news_count_1h       : articles in past 60 min (before PIT cut)
  news_count_6h       : articles in past 6 h
  news_count_24h      : articles in past 24 h
  news_bullish_1h     : fraction of 1h articles with bullish sentiment
  news_bearish_1h     : fraction of 1h articles with bearish sentiment
  news_net_sentiment  : bullish_1h - bearish_1h  ∈ [-1, 1]
  news_spike_flag     : 1 if news_count_1h > NEWS_SPIKE_THRESH

Blockers
─────────
  If POLYGON_API_KEY is not set, all features return 0.0 and a warning
  is logged.  The module is designed to degrade gracefully so the rest of
  the pipeline can run price-only.

  If api.polygon.io is unreachable (network block), the same 0.0 fallback
  fires and the specific error is re-raised as a NewsUnavailableError so
  callers can distinguish "no key" from "blocked host".

Usage
─────
  from research.news_store import fetch_news, news_to_features, empty_news_features

  articles = fetch_news("SPY",
                        start_utc="2024-11-15T09:00:00Z",
                        end_utc="2024-11-15T14:30:00Z")
  features = news_to_features(articles, decision_et_naive)

⚠️  POLYGON_API_KEY security
─────────────────────────────
  export POLYGON_API_KEY=<your_key>
  Never hardcode or commit your key.
"""

from __future__ import annotations

import logging
import os
from datetime import timezone
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

FEED_DELAY_MINUTES = 5       # conservative intraday feed lag assumption
NEWS_SPIKE_THRESH  = 3       # articles/hour that constitute a spike
_POLYGON_NEWS_URL  = "https://api.polygon.io/v2/reference/news"
_MAX_ARTICLES      = 50      # per 24-h window cap


class NewsUnavailableError(RuntimeError):
    """Raised when the news endpoint cannot be reached (network block, timeout)."""


# ── helpers ───────────────────────────────────────────────────────────────────

def _get_api_key() -> str:
    key = os.environ.get("POLYGON_API_KEY", "")
    if not key:
        raise ValueError(
            "POLYGON_API_KEY environment variable is not set.\n"
            "Export it before running:\n"
            "  export POLYGON_API_KEY=<your_key>\n"
            "⚠️  Never hardcode or commit your API key to git."
        )
    return key


def _et_naive_to_utc_str(et_naive: pd.Timestamp) -> str:
    """Convert tz-naive ET timestamp to ISO-8601 UTC string for Polygon."""
    import pytz
    et_tz  = pytz.timezone("America/New_York")
    localized = et_tz.localize(et_naive.to_pydatetime())
    utc_dt = localized.astimezone(timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_str_to_et_naive(utc_str: str) -> pd.Timestamp:
    """Parse a Polygon published_utc string to tz-naive ET."""
    ts_utc = pd.Timestamp(utc_str, tz="UTC")
    return ts_utc.tz_convert("America/New_York").tz_localize(None)


# ── public API ────────────────────────────────────────────────────────────────

def fetch_news(
    ticker: str,
    start_utc: str,
    end_utc: str,
    api_key: Optional[str] = None,
    limit: int = _MAX_ARTICLES,
) -> list[dict]:
    """
    Fetch Polygon news articles for `ticker` within [start_utc, end_utc].

    Parameters
    ----------
    ticker     : e.g. "SPY"
    start_utc  : ISO-8601 UTC string, e.g. "2024-11-15T09:00:00Z"
    end_utc    : ISO-8601 UTC string
    api_key    : override env var (for testing only)
    limit      : max articles per request

    Returns
    -------
    list of dicts, each with keys:
        published_utc, title, description, tickers, insights (list)

    Raises
    ------
    ValueError             : POLYGON_API_KEY not set
    NewsUnavailableError   : network unreachable / host blocked
    """
    import requests

    key = api_key or _get_api_key()

    params = {
        "ticker":                ticker,
        "published_utc.gte":     start_utc,
        "published_utc.lte":     end_utc,
        "limit":                 limit,
        "sort":                  "published_utc",
        "order":                 "asc",
        "apiKey":                key,
    }

    try:
        resp = requests.get(_POLYGON_NEWS_URL, params=params, timeout=10)
    except requests.exceptions.ConnectionError as exc:
        raise NewsUnavailableError(
            f"Cannot reach api.polygon.io: {exc}\n"
            "This cloud environment's network policy may be blocking the host.\n"
            "To allow it: add api.polygon.io to your environment's allowed hosts\n"
            "in the Claude Code settings, or run the pipeline locally."
        ) from exc

    if resp.status_code == 403:
        raise PermissionError(
            "Polygon returned 403 for the news endpoint. "
            "Your plan may not include news access, or your API key is invalid."
        )
    resp.raise_for_status()

    return resp.json().get("results", [])


def news_to_features(
    articles: list[dict],
    decision_time_et: pd.Timestamp,
    feed_delay_minutes: int = FEED_DELAY_MINUTES,
) -> dict[str, float]:
    """
    Convert a list of Polygon news articles to scalar features, applying the
    PIT cut: only articles published at least feed_delay_minutes before
    decision_time_et are treated as known.

    Parameters
    ----------
    articles           : output of fetch_news()
    decision_time_et   : tz-naive ET timestamp of the decision bar's close
    feed_delay_minutes : articles must be this many minutes old to be usable

    Returns
    -------
    dict of scalar features (see module docstring for names)
    """
    if not articles:
        return empty_news_features()

    cut_et = decision_time_et - pd.Timedelta(minutes=feed_delay_minutes)

    parsed = []
    for art in articles:
        pub_utc = art.get("published_utc", "")
        if not pub_utc:
            continue
        pub_et = _utc_str_to_et_naive(pub_utc)
        if pub_et > cut_et:
            continue  # ← PIT cut: article not yet usable at decision time
        sentiment = _extract_sentiment(art, ticker="SPY")
        parsed.append({"pub_et": pub_et, "sentiment": sentiment})

    if not parsed:
        return empty_news_features()

    df = pd.DataFrame(parsed)
    df = df[df["pub_et"] <= cut_et].copy()

    now = cut_et
    h1  = now - pd.Timedelta(hours=1)
    h6  = now - pd.Timedelta(hours=6)
    h24 = now - pd.Timedelta(hours=24)

    df_1h  = df[df["pub_et"] >= h1]
    df_6h  = df[df["pub_et"] >= h6]
    df_24h = df[df["pub_et"] >= h24]

    cnt_1h  = len(df_1h)
    cnt_6h  = len(df_6h)
    cnt_24h = len(df_24h)

    bull_1h = float((df_1h["sentiment"] > 0).sum()) / max(cnt_1h, 1)
    bear_1h = float((df_1h["sentiment"] < 0).sum()) / max(cnt_1h, 1)

    return {
        "news_count_1h":      float(cnt_1h),
        "news_count_6h":      float(cnt_6h),
        "news_count_24h":     float(cnt_24h),
        "news_bullish_1h":    round(bull_1h, 4),
        "news_bearish_1h":    round(bear_1h, 4),
        "news_net_sentiment": round(bull_1h - bear_1h, 4),
        "news_spike_flag":    1.0 if cnt_1h >= NEWS_SPIKE_THRESH else 0.0,
    }


def empty_news_features() -> dict[str, float]:
    """Return zero-valued news features (used when news is unavailable)."""
    return {
        "news_count_1h":      0.0,
        "news_count_6h":      0.0,
        "news_count_24h":     0.0,
        "news_bullish_1h":    0.0,
        "news_bearish_1h":    0.0,
        "news_net_sentiment": 0.0,
        "news_spike_flag":    0.0,
    }


def _extract_sentiment(article: dict, ticker: str) -> int:
    """
    Extract net sentiment for `ticker` from a Polygon article dict.
    Returns +1 (bullish), -1 (bearish), or 0 (neutral/unknown).
    Uses article.insights[].sentiment when available.
    """
    insights = article.get("insights", [])
    for ins in insights:
        if ins.get("ticker", "").upper() == ticker.upper():
            s = ins.get("sentiment", "").lower()
            if s == "positive":
                return 1
            if s == "negative":
                return -1
    return 0


# ── convenience: build news feature set for a decision bar ───────────────────

def get_news_features_for_bar(
    ticker: str,
    decision_time_et: pd.Timestamp,
    lookback_hours: int = 24,
    feed_delay_minutes: int = FEED_DELAY_MINUTES,
) -> tuple[dict[str, float], str]:
    """
    Fetch and join news features for a single decision bar.

    Returns (features_dict, status_message) where status is one of:
        "ok:<N> articles"
        "no_key"
        "blocked:<error>"
        "empty"
    """
    try:
        key = _get_api_key()
    except ValueError:
        logger.warning("News unavailable: POLYGON_API_KEY not set. Using zero features.")
        return empty_news_features(), "no_key"

    start_et  = decision_time_et - pd.Timedelta(hours=lookback_hours)
    start_utc = _et_naive_to_utc_str(start_et)
    end_utc   = _et_naive_to_utc_str(decision_time_et)

    try:
        articles = fetch_news(ticker, start_utc, end_utc, api_key=key)
    except NewsUnavailableError as exc:
        logger.warning("News endpoint unreachable: %s", exc)
        return empty_news_features(), f"blocked:{exc}"
    except Exception as exc:
        logger.warning("News fetch failed: %s", exc)
        return empty_news_features(), f"error:{exc}"

    features = news_to_features(articles, decision_time_et, feed_delay_minutes)
    status   = f"ok:{len(articles)} articles fetched, {int(features['news_count_24h'])} within PIT cut"
    return features, status
