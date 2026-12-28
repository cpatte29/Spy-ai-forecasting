"""
research/
─────────
Research and paper-trading backend for the SPY AI forecasting project.

Modules
───────
  experiment   – constants: horizon, interval, session, feature groups
  data_store   – backfill, cache, load SPY 5m bars
  level_tester – price-level encounter analysis
  ablation     – feature contribution ablation study
  paper_trader – paper-trading policy with P&L / drawdown
  leakage_guard– leakage detection tests
"""

from .experiment import (
    TICKER, INTERVAL, HORIZON_BARS, BARS_PER_SESSION,
    SESSION_OPEN, SESSION_CLOSE, PAPER_COST_BP, FEATURE_GROUPS,
)
from .data_store import backfill, load_cached, describe_cache
from .level_tester import run_level_reactions
from .ablation import run_ablation
from .paper_trader import run_paper_policy
from .leakage_guard import run_leakage_tests

__all__ = [
    "TICKER", "INTERVAL", "HORIZON_BARS", "BARS_PER_SESSION",
    "SESSION_OPEN", "SESSION_CLOSE", "PAPER_COST_BP", "FEATURE_GROUPS",
    "backfill", "load_cached", "describe_cache",
    "run_level_reactions", "run_ablation",
    "run_paper_policy", "run_leakage_tests",
]
