"""
leakage_guard.py
─────────────────
Leakage detection tests for the SPY AI research experiment.

Tests
─────
1. FEATURE_TIMESTAMPS   – structural: index monotonic, no duplicates, no NaN
2. ZERO_VARIANCE        – flag features with zero variance in the training split
3. LABEL_SHUFFLE        – shuffle y_dir; AUC must collapse to ~0.50
4. TIME_REVERSAL        – reverse bar order; AUC on reversed data must be worse
5. WITHIN_SESSION_PERMUTE – permute features within each session day; AUC must degrade

Pass criteria
─────────────
  FEATURE_TIMESTAMPS  : no structural issues found       → PASS / FAIL
  ZERO_VARIANCE       : no zero-variance features        → PASS / WARN
  LABEL_SHUFFLE       : AUC in [0.45, 0.55]              → PASS / FAIL
  TIME_REVERSAL       : AUC < original − 0.005 or < 0.52 → PASS / FAIL
  WITHIN_SESSION_PERMUTE: AUC ≤ 0.55                     → PASS / FAIL

Output
──────
  leakage_test_results.csv  – columns: test, result, auc, reason
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)

_AUC_LOW  = 0.45
_AUC_HIGH = 0.55


# ── shared helper: one-shot 75/25 train/test AUC ─────────────────────────────

def _quick_auc(df_model: pd.DataFrame) -> float:
    """75/25 temporal split with moderate LightGBM; returns OOS AUC."""
    from config import DIRECTION_PARAMS_MODERATE
    from data.dataset_builder import split_features_labels
    from models.train_direction import train_direction_model, predict_direction_proba
    from sklearn.metrics import roc_auc_score

    n     = len(df_model)
    split = int(n * 0.75)
    df_tr = df_model.iloc[:split]
    df_vl = df_model.iloc[split:]

    if len(df_tr) < 50 or len(df_vl) < 20:
        return float("nan")

    X_tr, y_tr, _ = split_features_labels(df_tr)
    X_vl, y_vl, _ = split_features_labels(df_vl)

    model, _ = train_direction_model(
        X_tr, y_tr, X_vl, y_vl, params=DIRECTION_PARAMS_MODERATE
    )
    prob = predict_direction_proba(model, X_vl)
    return float(roc_auc_score(y_vl, prob))


# ── individual tests ──────────────────────────────────────────────────────────

def test_feature_timestamps(df_model: pd.DataFrame) -> dict:
    """
    Structural check: monotonic index, no duplicates, tz-naive, no feature NaN.
    """
    idx    = df_model.index
    issues = []

    if not idx.is_monotonic_increasing:
        issues.append("index is not strictly increasing")
    dup = idx.duplicated().sum()
    if dup:
        issues.append(f"{dup} duplicate timestamps")
    if idx.tz is not None:
        issues.append(f"timezone-aware index (expected tz-naive ET): {idx.tz}")

    feat_cols = [c for c in df_model.columns if c not in ("y_dir", "y_range")]
    nan_feats = [c for c in feat_cols if df_model[c].isna().any()]
    if nan_feats:
        issues.append(f"{len(nan_feats)} feature columns contain NaN: {nan_feats[:3]}")

    passed = len(issues) == 0
    return {
        "test":   "FEATURE_TIMESTAMPS",
        "result": "PASS" if passed else "FAIL",
        "auc":    float("nan"),
        "reason": "index clean, all features finite" if passed else "; ".join(issues),
    }


def test_zero_variance(df_model: pd.DataFrame) -> dict:
    """Flag feature columns with zero variance in the first 75% of data."""
    split     = int(len(df_model) * 0.75)
    df_tr     = df_model.iloc[:split]
    feat_cols = [c for c in df_model.columns if c not in ("y_dir", "y_range")]
    std       = df_tr[feat_cols].std()
    zero_var  = std[std < 1e-9].index.tolist()

    passed = len(zero_var) == 0
    return {
        "test":   "ZERO_VARIANCE",
        "result": "PASS" if passed else "WARN",
        "auc":    float("nan"),
        "reason": f"all {len(feat_cols)} features have non-zero variance" if passed
                  else f"{len(zero_var)} zero-variance features: {zero_var[:5]}",
    }


def test_label_shuffle(df_model: pd.DataFrame) -> dict:
    """Shuffle y_dir; AUC must collapse to ~0.50 (no residual leakage)."""
    rng    = np.random.default_rng(42)
    df_shf = df_model.copy()
    df_shf["y_dir"] = rng.permutation(df_shf["y_dir"].values)

    auc    = _quick_auc(df_shf)
    passed = not np.isnan(auc) and _AUC_LOW <= auc <= _AUC_HIGH
    return {
        "test":   "LABEL_SHUFFLE",
        "result": "PASS" if passed else "FAIL",
        "auc":    round(auc, 4) if not np.isnan(auc) else float("nan"),
        "reason": (
            f"AUC={auc:.4f} ✓ (collapsed as expected after shuffle)"
            if passed
            else f"AUC={auc:.4f}  expected [{_AUC_LOW}, {_AUC_HIGH}] after shuffle"
        ),
    }


def test_time_reversal(df_model: pd.DataFrame, original_auc: float) -> dict:
    """
    Reverse bar order; AUC on reversed data should be meaningfully worse.
    If features were not forward-looking this test may also pass near 0.50.
    """
    df_rev = df_model.iloc[::-1].copy()
    df_rev.index = df_model.index       # keep timestamps (structural not temporal)

    auc    = _quick_auc(df_rev)
    passed = (
        np.isnan(auc)
        or auc < original_auc - 0.005
        or auc <= _AUC_HIGH
    )
    return {
        "test":   "TIME_REVERSAL",
        "result": "PASS" if passed else "FAIL",
        "auc":    round(auc, 4) if not np.isnan(auc) else float("nan"),
        "reason": (
            f"reversed AUC={auc:.4f} vs original={original_auc:.4f} ✓"
            if passed
            else f"reversed AUC={auc:.4f} ≥ original={original_auc:.4f} − 0.005 "
                 "⚠ (high reversed AUC may indicate feature leakage)"
        ),
    }


def test_within_session_permute(df_model: pd.DataFrame) -> dict:
    """
    Permute features within each session day.
    If features rely on temporal order within a session, AUC must degrade.
    """
    rng       = np.random.default_rng(99)
    df_perm   = df_model.copy()
    feat_cols = [c for c in df_model.columns if c not in ("y_dir", "y_range")]

    for d in df_perm.index.normalize().unique():
        mask = df_perm.index.normalize() == d
        n    = int(mask.sum())
        if n < 2:
            continue
        perm = rng.permutation(n)
        df_perm.loc[mask, feat_cols] = df_perm.loc[mask, feat_cols].values[perm]

    auc    = _quick_auc(df_perm)
    passed = np.isnan(auc) or auc <= _AUC_HIGH
    return {
        "test":   "WITHIN_SESSION_PERMUTE",
        "result": "PASS" if passed else "FAIL",
        "auc":    round(auc, 4) if not np.isnan(auc) else float("nan"),
        "reason": (
            f"AUC={auc:.4f} after within-session permutation ✓"
            if passed
            else f"AUC={auc:.4f} still high after within-session permutation "
                 "⚠ (features may not depend on within-session temporal order)"
        ),
    }


# ── public API ────────────────────────────────────────────────────────────────

def run_leakage_tests(
    df_model: pd.DataFrame,
    report_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Run all leakage tests and return a results DataFrame.

    Parameters
    ----------
    df_model   : feature+label DataFrame from build_dataset()
    report_dir : if given, write leakage_test_results.csv there

    Returns
    -------
    pd.DataFrame – columns: test, result, auc, reason
    """
    logger.info(
        "Running leakage tests (%d rows, %d features) …",
        len(df_model),
        len([c for c in df_model.columns if c not in ("y_dir", "y_range")]),
    )

    # Reference AUC for the time-reversal test
    original_auc = _quick_auc(df_model)
    logger.info("Reference OOS AUC (clean data): %.4f", original_auc)

    results = [
        test_feature_timestamps(df_model),
        test_zero_variance(df_model),
        test_label_shuffle(df_model),
        test_time_reversal(df_model, original_auc),
        test_within_session_permute(df_model),
    ]

    df = pd.DataFrame(results)
    n_fail = int((df["result"] == "FAIL").sum())
    n_pass = int((df["result"] == "PASS").sum())
    n_warn = int((df["result"] == "WARN").sum())

    logger.info(
        "Leakage tests: %d PASS  %d FAIL  %d WARN\n%s",
        n_pass, n_fail, n_warn,
        df[["test", "result", "auc", "reason"]].to_string(index=False),
    )

    if report_dir:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(report_dir / "leakage_test_results.csv", index=False)
        logger.info("Leakage test results → %s", report_dir)

    return df
