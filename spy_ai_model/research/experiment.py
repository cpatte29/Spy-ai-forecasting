"""
experiment.py
─────────────
Research experiment constants.

30-minute horizon on SPY 5-minute bars.
Exchange calendar: US regular session 09:30–16:00 ET, weekdays only.
"""

TICKER        = "SPY"
INTERVAL      = "5m"
HORIZON_BARS  = 6     # 30 minutes at 5m (6 bars × 5 min = 30 min)
BARS_PER_SESSION = 78 # 09:30 → 16:00 = 6.5 h × 12 bars/h = 78 bars

SESSION_OPEN  = "09:30"
SESSION_CLOSE = "16:00"

# Paper policy transaction cost (one-way, basis points)
# 0.5bp half-spread + 0.5bp commission + 0.5bp slippage
PAPER_COST_BP = 1.5

# Walk-forward parameters for the research experiment
# TRAIN_DAYS=63 ≈ 3 months, VAL_DAYS=10 ≈ 2 weeks, STEP_DAYS=10
WF_TRAIN_DAYS = 63
WF_VAL_DAYS   = 10
WF_STEP_DAYS  = 10

# ── Feature groups for the ablation study ─────────────────────────────────────
# Built incrementally: each group is a strict superset of the previous one.
# "all": None → use every feature column in df_model.

_BASELINE = [
    "ret_1", "ret_5", "rv_5", "vol_rel_5",
]

_PRICE_VOL = _BASELINE + [
    "ret_3", "ret_15", "ret_30",
    "dist_ema_9", "dist_ema_20", "dist_ema_50", "dist_ema_200",
    "slope_ema_9_5", "slope_ema_20_5",
    "dist_vwap", "vwap_slope_5",
    "rv_15", "rv_30",
    "range_mean_5", "range_mean_15",
    "body_to_range", "upper_wick_to_range", "lower_wick_to_range", "close_location",
    "vol_rel_15",
    "rolling_high_15_dist", "rolling_low_15_dist",
]

_PLUS_LEVELS = _PRICE_VOL + [
    # time + session structure
    "minutes_since_open", "tod_sin", "tod_cos", "minutes_to_close", "day_of_week",
    # opening range breakout
    "opening_range_high", "opening_range_low",
    "dist_orb_high", "dist_orb_low", "orb_break_flag", "orb_reject_flag",
    "power_hour_flag", "lunch_hour_flag",
    # VWAP regime
    "vwap_reclaim_flag", "vwap_loss_flag",
    "vwap_trend_strength", "vwap_distance_percentile",
    # volatility regime
    "rv_regime_pct", "vol_trend_5", "signal_noise_ratio",
]

_PLUS_NEWS = _PLUS_LEVELS + [
    # overnight gap + prior-day context (news proxy — no news API required)
    "overnight_gap_pct", "dist_prior_high", "dist_prior_low",
    "dist_prior_close", "prior_day_range", "prior_day_trend",
    "opened_in_prior_range", "prior_close_reclaimed", "gap_fill_pct",
    "prior_day_return_pct", "opened_above_prior_high_flag",
    "opened_below_prior_low_flag", "prior_day_vwap_distance",
]

FEATURE_GROUPS: dict[str, list[str] | None] = {
    "baseline":    _BASELINE,
    "price_vol":   _PRICE_VOL,
    "plus_levels": _PLUS_LEVELS,
    "plus_news":   _PLUS_NEWS,
    "all":         None,       # None → use all feature columns in df_model
}
