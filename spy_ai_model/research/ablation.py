"""
ablation.py
───────────
Feature-contribution ablation study for the SPY AI research experiment.

For each feature group defined in experiment.FEATURE_GROUPS, run a
walk-forward validation restricted to that feature subset and record
the OOS direction metrics.

Feature groups (cumulative)
─────────────────────────────
  baseline    4 features  ret_1, ret_5, rv_5, vol_rel_5
  price_vol  ~26 features  add all momentum / trend / volatility / candlestick
  plus_levels ~44 features  add session, ORB, VWAP-regime, vol-regime
  plus_news  ~57 features  add overnight gap + prior-day context (news proxy)
  all         all features  use every column in df_model

A missing feature (not yet added in feature_engineering) is silently
skipped, so the study degrades gracefully with older cached datasets.

Output
──────
  feature_contribution_table.csv  – one row per group:
      group, n_features, dir_brier, dir_auc, dir_logloss,
      brier_vs_baseline, auc_vs_baseline
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from research.experiment import FEATURE_GROUPS

logger = logging.getLogger(__name__)


def _walk_forward_subset(
    df_model: pd.DataFrame,
    feature_cols: list[str] | None,
) -> dict:
    """
    Run walk-forward CV restricted to feature_cols.
    None means use every feature column in df_model.
    """
    from config import DIRECTION_PARAMS_MODERATE
    from evaluation.walk_forward import walk_forward_cv

    if feature_cols is None:
        df_sub = df_model
    else:
        available = [c for c in feature_cols if c in df_model.columns]
        missing   = [c for c in feature_cols if c not in df_model.columns]
        if missing:
            logger.debug(
                "Ablation: %d features not in dataset (skipped): %s%s",
                len(missing), missing[:5], " …" if len(missing) > 5 else "",
            )
        label_cols = ["y_dir", "y_range"]
        df_sub = df_model[available + label_cols]

    return walk_forward_cv(df_sub, direction_params=DIRECTION_PARAMS_MODERATE)


def run_ablation(
    df_model: pd.DataFrame,
    groups: list[str] | None = None,
    report_dir: Path | None = None,
) -> pd.DataFrame:
    """
    Run the feature ablation study.

    Parameters
    ----------
    df_model   : full feature+label DataFrame from build_dataset()
    groups     : group names to run; None = all groups in experiment.FEATURE_GROUPS
    report_dir : if given, write feature_contribution_table.csv there

    Returns
    -------
    pd.DataFrame – one row per group with OOS direction metrics.
    """
    from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

    group_names = groups if groups is not None else list(FEATURE_GROUPS.keys())

    all_feature_cols = [c for c in df_model.columns if c not in ("y_dir", "y_range")]
    logger.info(
        "Feature ablation: %d groups, dataset has %d features, %d rows",
        len(group_names), len(all_feature_cols), len(df_model),
    )

    rows = []
    for grp_name in group_names:
        if grp_name not in FEATURE_GROUPS:
            logger.warning("Unknown ablation group '%s' – skipped.", grp_name)
            continue

        feature_cols = FEATURE_GROUPS[grp_name]
        if feature_cols is None:
            n_features = len(all_feature_cols)
        else:
            n_features = len([c for c in feature_cols if c in df_model.columns])

        logger.info("  Running group '%s' (%d features) …", grp_name, n_features)

        try:
            wf     = _walk_forward_subset(df_model, feature_cols)
            y_true = wf["oos_dir_true"]
            y_prob = wf["oos_dir_proba"]

            brier   = brier_score_loss(y_true, y_prob)
            auc     = roc_auc_score(y_true, y_prob)
            logloss = log_loss(y_true, y_prob)
        except Exception as exc:
            logger.error("Ablation group '%s' failed: %s", grp_name, exc)
            brier = auc = logloss = np.nan

        rows.append({
            "group":        grp_name,
            "n_features":   n_features,
            "dir_brier":    round(brier,   4),
            "dir_auc":      round(auc,     4),
            "dir_logloss":  round(logloss, 4),
        })

    result = pd.DataFrame(rows)

    # Compute delta vs baseline (lower Brier = better, higher AUC = better)
    if "baseline" in result["group"].values:
        base_brier = float(result.loc[result["group"] == "baseline", "dir_brier"].iloc[0])
        base_auc   = float(result.loc[result["group"] == "baseline", "dir_auc"].iloc[0])
        result["brier_vs_baseline"] = (result["dir_brier"] - base_brier).round(4)
        result["auc_vs_baseline"]   = (result["dir_auc"]   - base_auc).round(4)

    logger.info("\nFeature contribution table:\n%s", result.to_string(index=False))

    if report_dir:
        report_dir = Path(report_dir)
        report_dir.mkdir(parents=True, exist_ok=True)
        result.to_csv(report_dir / "feature_contribution_table.csv", index=False)
        logger.info("Feature contribution table → %s", report_dir)

    return result
