"""Prompt templates for policy training/inference."""

from __future__ import annotations

PLANNER_TEMPLATE = """
You are PlannerAgent. Select one action from the candidate set.
Return strict JSON only with schema keys:
mode, action_type, target_drug, replacement_drug, dose_bucket, taper_days, monitoring_plan, candidate_id, confidence
"""

SUPERVISOR_TEMPLATE = """
You are SupervisorAgent. Choose macro mode: REGIMEN_OPT, DOSE_OPT, or REVIEW.
"""
