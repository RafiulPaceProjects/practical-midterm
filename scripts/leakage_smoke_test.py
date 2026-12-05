#!/usr/bin/env python3
"""LEAK001 smoke test: no banned field may appear in the planned feature list.

The prediction moment is when the initial cycle-inspection score is recorded.
Anything from the target (re-inspection) visit, or dated on/after that moment,
is banned. Ambiguous = banned.
"""
import sys

BANNED = {
    # target-visit fields
    "target_score", "target_inspection_date", "target_grade", "target_grade_date",
    "target_action", "target_violation_code", "target_violation_description",
    "target_critical_flag", "target_grade_pending",
    # same-visit violation text (any visit at/after the moment)
    "violation_description", "violation_code", "critical_flag",
    # adjudication / outcome
    "adjudication_result", "hearing_result", "ecb_penalty", "oath_status",
    # leakage-by-timing
    "days_until_reinspection", "reinspection_outcome",
}

PLANNED = {
    # initial-visit record, known at the moment its score is recorded
    "initial_score", "initial_inspection_date", "initial_violation_count",
    "initial_critical_count", "initial_violation_codes_at_visit",
    # history strictly before the moment
    "prior_visit_count", "prior_mean_score", "prior_bc_share",
    "days_since_prior", "has_history", "prior_critical_share",
    # establishment context (static/dated before)
    "cuisine_description", "boro", "latitude", "longitude", "zip_code",
    # building / neighbourhood, as-of before the moment
    "pluto_yearbuilt", "pluto_numfloors", "pluto_bldgarea", "pluto_landuse",
    "rodent_prior_inspections", "rodent_prior_fail_rate",
    "dob_prior_violations_2y", "dob_open_violations",
    # 311 strictly before the moment (NOT between initial and re-inspection)
    "sr_311_prior_90d", "sr_311_food_prior_180d",
    # calendar
    "month_sin", "month_cos", "weekday",
}

overlap = sorted(BANNED & PLANNED)
print(f"banned={len(BANNED)} planned={len(PLANNED)} overlap={len(overlap)}")
if overlap:
    print("LEAK001 FAIL:", ", ".join(overlap))
    sys.exit(1)
print("LEAK001 PASS: zero banned fields in planned feature list")
