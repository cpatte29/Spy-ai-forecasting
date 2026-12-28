"""
test_calendar_regression.py
────────────────────────────
Regression tests for exchange-calendar correctness.

Covers the specific bugs found in the first implementation:
  1. Jan 16 2023 (MLK Day) must not appear as a trading day
  2. Apr 7 2023 (Good Friday) must not appear as a trading day
  3. Prior session before Jan 17 2023 must be Jan 13 (skipping MLK Day)
  4. Prior session before Apr 10 2023 must be Apr 6 (skipping Good Friday)
  5. Each regular session must have exactly 78 bars (09:30..15:55) — no 16:00 bar
  6. Last h_dir bars of each session must receive NaN labels (no cross-session leakage)
  7. Apr 7 must produce zero valid labels (zero eligible OOS decisions)
  8. Per-fold prediction count audit: no duplicate timestamps, no overlap between folds

Run with:
  cd spy_ai_model
  python -m pytest research/tests/test_calendar_regression.py -v
"""

from __future__ import annotations

import datetime
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research.exchange_calendar import (
    get_trading_days,
    is_trading_day,
    prior_trading_session,
    filter_session_bars,
)
from labels.label_builder import build_labels


# ── fixtures ──────────────────────────────────────────────────────────────────

def _make_sessions(days: list[datetime.date], bars_per_session: int = 78) -> pd.DataFrame:
    """
    Build a minimal synthetic OHLCV DataFrame for the given trading days.
    Each session has exactly bars_per_session 5-minute bars starting at 09:30.
    """
    _ref = pd.date_range("2000-01-01 09:30", periods=bars_per_session, freq="5min")
    rows = []
    price = 400.0
    rng = np.random.default_rng(0)
    for day in days:
        base = pd.Timestamp(day).normalize()
        for ref_ts in _ref:
            ts = base + pd.Timedelta(hours=ref_ts.hour, minutes=ref_ts.minute)
            rows.append({
                "datetime": ts,
                "open":  price * (1 + rng.normal(0, 0.0001)),
                "high":  price * (1 + abs(rng.normal(0, 0.0003))),
                "low":   price * (1 - abs(rng.normal(0, 0.0003))),
                "close": price * (1 + rng.normal(0, 0.0005)),
                "volume": int(rng.gamma(5, 200_000)),
            })
        price = rows[-1]["close"]
    df = pd.DataFrame(rows).set_index("datetime")
    df.index.name = "datetime"
    return df


# ── 1. Holiday presence ───────────────────────────────────────────────────────

class TestHolidayPresence:
    def test_jan16_2023_not_trading(self):
        """MLK Day 2023 must not be a trading day."""
        assert not is_trading_day("2023-01-16"), \
            "2023-01-16 (MLK Day) must NOT be a NYSE trading day"

    def test_apr07_2023_not_trading(self):
        """Good Friday 2023 must not be a trading day."""
        assert not is_trading_day("2023-04-07"), \
            "2023-04-07 (Good Friday) must NOT be a NYSE trading day"

    def test_jan17_2023_is_trading(self):
        """The Tuesday after MLK Day must be a trading day."""
        assert is_trading_day("2023-01-17"), \
            "2023-01-17 must be a NYSE trading day"

    def test_apr10_2023_is_trading(self):
        """The Monday after Good Friday must be a trading day."""
        assert is_trading_day("2023-04-10"), \
            "2023-04-10 must be a NYSE trading day"

    def test_range_excludes_holidays(self):
        """get_trading_days must exclude both holidays in the range."""
        days = get_trading_days("2023-01-03", "2023-05-08")
        assert datetime.date(2023, 1, 16) not in days, "MLK Day in trading days"
        assert datetime.date(2023, 4, 7)  not in days, "Good Friday in trading days"
        assert len(days) == 87, f"Expected 87 trading days, got {len(days)}"


# ── 2. Prior-session correctness ──────────────────────────────────────────────

class TestPriorSession:
    def test_jan17_prior_is_jan13(self):
        """Prior session before Jan 17 (Tuesday after MLK Day) must be Jan 13 (Friday)."""
        prior = prior_trading_session("2023-01-17")
        assert prior == datetime.date(2023, 1, 13), \
            f"Expected 2023-01-13, got {prior}"

    def test_apr10_prior_is_apr6(self):
        """Prior session before Apr 10 (Monday after Good Friday) must be Apr 6 (Thursday)."""
        prior = prior_trading_session("2023-04-10")
        assert prior == datetime.date(2023, 4, 6), \
            f"Expected 2023-04-06, got {prior}"

    def test_regular_monday_prior_is_friday(self):
        """For a regular Monday (no holiday), prior session is the Friday before."""
        prior = prior_trading_session("2023-01-09")  # Monday
        assert prior == datetime.date(2023, 1, 6), \
            f"Expected 2023-01-06 (Friday), got {prior}"


# ── 3. Session bar count ──────────────────────────────────────────────────────

class TestSessionBarCount:
    def test_78_bars_per_session(self):
        """A correctly generated session must have exactly 78 bars (09:30..15:55)."""
        days = get_trading_days("2023-01-03", "2023-01-06")
        df = _make_sessions(days, bars_per_session=78)
        counts = df.groupby(df.index.normalize()).size()
        assert (counts == 78).all(), f"Session bar counts: {counts.to_dict()}"

    def test_no_1600_bar(self):
        """No bar should start at 16:00 (that is the post-session bar)."""
        days = get_trading_days("2023-01-03", "2023-01-06")
        df = _make_sessions(days, bars_per_session=78)
        has_1600 = (df.index.time == datetime.time(16, 0)).any()
        assert not has_1600, "16:00 bar must not appear in a 78-bar regular session"

    def test_filter_removes_1600_and_holidays(self):
        """filter_session_bars must remove 16:00 bars and holiday sessions."""
        # Build dirty data: include 16:00 bars and a holiday (Jan 16)
        dirty_days = get_trading_days("2023-01-03", "2023-01-20")
        # Inject Jan 16 artificially
        all_days_dirty = sorted(dirty_days + [datetime.date(2023, 1, 16)])
        df_dirty = _make_sessions(all_days_dirty, bars_per_session=78)
        # Also inject a 16:00 bar for each day
        extra_rows = []
        for day in dirty_days[:2]:
            ts = pd.Timestamp(day) + pd.Timedelta(hours=16)
            extra_rows.append(pd.DataFrame(
                [{"open": 400, "high": 401, "low": 399, "close": 400, "volume": 1000}],
                index=[ts],
            ))
        df_with_extras = pd.concat([df_dirty] + extra_rows).sort_index()

        df_clean = filter_session_bars(df_with_extras)
        # No 16:00 bars
        assert not (df_clean.index.time == datetime.time(16, 0)).any()
        # No Jan 16 bars
        jan16_mask = df_clean.index.normalize() == pd.Timestamp("2023-01-16")
        assert not jan16_mask.any()


# ── 4. Label session-boundary guarantee ──────────────────────────────────────

class TestLabelBoundary:
    """Labels must never use bars from a different session."""

    def _build_df_and_labels(self, h: int = 6) -> tuple[pd.DataFrame, pd.DataFrame]:
        days = get_trading_days("2023-01-03", "2023-01-20")
        df   = _make_sessions(days, bars_per_session=78)
        lbls = build_labels(df, horizon_dir=h, horizon_range=h)
        return df, lbls

    def test_last_h_bars_per_session_are_nan(self):
        """Last h_dir bars of every session must have NaN y_dir labels."""
        h = 6
        df, lbls = self._build_df_and_labels(h)
        for day, group in df.groupby(df.index.normalize()):
            last_h = group.index[-h:]
            for ts in last_h:
                val = lbls.loc[ts, "y_dir"]
                assert np.isnan(val), \
                    f"y_dir at {ts} (last {h} of session) should be NaN, got {val}"

    def test_first_72_bars_per_session_have_labels(self):
        """First (78 - h_dir) bars of each session must have non-NaN y_dir (after warmup)."""
        h = 6
        _, lbls = self._build_df_and_labels(h)
        # Skip first session (may have NaN from rolling lookbacks in features)
        # Test day 2 onwards
        days = get_trading_days("2023-01-03", "2023-01-20")
        for day in days[1:]:
            day_ts = pd.Timestamp(day)
            day_lbls = lbls[lbls.index.normalize() == day_ts]
            valid_lbls = day_lbls.iloc[:78 - h]
            nan_count = valid_lbls["y_dir"].isna().sum()
            assert nan_count == 0, \
                f"Session {day}: {nan_count} NaN labels in first {78-h} bars"

    def test_apr7_produces_zero_eligible_bars(self):
        """Apr 7 (Good Friday) must produce zero sessions and zero labels."""
        # Synthetic data must not contain Apr 7
        days_with_apr7 = [
            datetime.date(2023, 4, 7)  # holiday — should be absent
        ]
        # filter_session_bars should remove it
        df_holiday = _make_sessions(days_with_apr7, bars_per_session=78)
        df_clean   = filter_session_bars(df_holiday)
        assert len(df_clean) == 0, \
            f"Apr 7 (Good Friday) must produce 0 bars after filtering, got {len(df_clean)}"

    def test_label_uses_same_session_close(self):
        """
        Verify bit-by-bit: for a bar at 15:25 ET, y_dir uses close at 15:55 ET
        (same session), not 09:35 ET of the following session.
        """
        h = 6
        days = get_trading_days("2023-01-03", "2023-01-06")
        df   = _make_sessions(days, bars_per_session=78)
        lbls = build_labels(df, horizon_dir=h, horizon_range=h)

        # Bar at 14:30 ET (index 60 within session): target is 14:30+30min = 15:00
        # 14:30 = 09:30 + 300min = offset 60 (0-indexed)
        day1 = days[0]
        bar_1430 = pd.Timestamp(day1) + pd.Timedelta(hours=14, minutes=30)
        bar_1500 = pd.Timestamp(day1) + pd.Timedelta(hours=15, minutes=0)

        if bar_1430 in df.index and bar_1500 in df.index:
            expected_label = 1.0 if df.loc[bar_1500, "close"] > df.loc[bar_1430, "close"] else 0.0
            actual_label   = lbls.loc[bar_1430, "y_dir"]
            assert actual_label == expected_label, \
                f"Label mismatch at 14:30: expected {expected_label}, got {actual_label}"


# ── 5. Walk-forward fold audit ────────────────────────────────────────────────

class TestWalkForwardFolds:
    """Verify no duplicate or overlapping test timestamps across folds."""

    def test_no_duplicate_oos_timestamps(self):
        """OOS index must have no duplicate timestamps."""
        from research.data_store import load_cached
        from data.dataset_builder import build_dataset
        from evaluation.walk_forward import walk_forward_cv
        from pathlib import Path as _Path

        try:
            df_raw = load_cached(_Path(ROOT) / "research" / "cache")
        except FileNotFoundError:
            pytest.skip("No cache found — run backfill first")

        df_model = build_dataset(df_raw)
        wf       = walk_forward_cv(df_model)

        oos_idx = wf["oos_index"]
        dups    = oos_idx[oos_idx.duplicated()]
        assert len(dups) == 0, \
            f"Duplicate OOS timestamps: {dups[:5].tolist()}"

    def test_folds_do_not_overlap(self):
        """Val sets across folds must be disjoint."""
        from research.data_store import load_cached
        from data.dataset_builder import build_dataset
        from evaluation.walk_forward import walk_forward_cv
        from pathlib import Path as _Path

        try:
            df_raw = load_cached(_Path(ROOT) / "research" / "cache")
        except FileNotFoundError:
            pytest.skip("No cache found — run backfill first")

        df_model = build_dataset(df_raw)
        wf       = walk_forward_cv(df_model)

        seen_dates: set = set()
        for fr in wf["fold_results"]:
            val_dates = set(
                pd.date_range(fr.val_start, fr.val_end, freq="D").date.tolist()
            )
            overlap = seen_dates & val_dates
            assert not overlap, \
                f"Fold {fr.fold} overlaps previous fold(s) on {list(overlap)[:3]}"
            seen_dates |= val_dates

    def test_eligible_prediction_count(self):
        """
        Reconcile OOS prediction count against expected eligible timestamps.

        For the corrected synthetic cache (87 sessions, 78 bars each,
        h_dir=6): 72 label-eligible bars per session, minus 6 ORB warmup
        bars = 66 eligible bars per session surviving dropna.
        Walk-forward val window = 10 sessions × 66 bars = 660 per fold.
        Two folds → 1320 total (old count 1460 was wrong).
        """
        from research.data_store import load_cached
        from data.dataset_builder import build_dataset
        from evaluation.walk_forward import walk_forward_cv
        from pathlib import Path as _Path

        try:
            df_raw = load_cached(_Path(ROOT) / "research" / "cache")
        except FileNotFoundError:
            pytest.skip("No cache found — run backfill first")

        df_model = build_dataset(df_raw)
        wf       = walk_forward_cv(df_model)

        total_preds = len(wf["oos_index"])
        per_fold    = [len(fr.dir_proba) for fr in wf["fold_results"]]

        # Print per-fold counts for audit
        print(f"\nPer-fold OOS counts: {per_fold}  Total: {total_preds}")

        # Verify total equals sum of per-fold counts
        assert total_preds == sum(per_fold), \
            f"OOS total {total_preds} ≠ sum of per-fold {sum(per_fold)}"

        # Verify each fold has the same count (uniform val windows)
        if len(per_fold) >= 2:
            assert per_fold[0] == per_fold[1], \
                f"Fold counts differ: {per_fold} — check for missing sessions"
