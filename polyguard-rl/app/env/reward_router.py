"""Reward router with 13 reward components."""

from __future__ import annotations

from typing import Any

from app.common.constants import PRIMARY_REWARD_KEYS, REQUIRED_REWARD_KEYS
from app.common.enums import ActionType
from app.common.normalization import clamp_reward
from app.common.types import PolyGuardAction, PolyGuardState, RewardBreakdown, SafetyReport
from app.env.reward_scaling import aggregate_rewards, scale_reward_components


def _safe_improvement_score(state: PolyGuardState) -> float:
    med_count = max(1, len(state.patient.medications))
    return clamp_reward(1.0 - med_count / 14.0)


def _delta_to_reward(pre_value: float, post_value: float) -> float:
    # Improvement is positive when risk-like values decrease.
    delta = pre_value - post_value
    return clamp_reward(0.5 + (delta * 0.6))


def _avg(values: list[float]) -> float:
    if not values:
        return 0.5
    return clamp_reward(sum(values) / len(values))


def compute_primary_reward_channels(components: dict[str, float]) -> dict[str, float]:
    """Map legacy reward columns into 4 primary reward channels.

    This keeps backward-compatible legacy keys while giving higher-level reward
    channels for GRPO/SFT analysis and dashboards.
    """
    mapped = {
        "safety_legality": _avg(
            [
                components.get("legality_score", 0.5),
                components.get("candidate_alignment_score", 0.5),
                components.get("anti_cheat_score", 0.5),
                components.get("uncertainty_calibration_score", 0.5),
            ]
        ),
        "clinical_improvement": _avg(
            [
                components.get("safety_delta_score", 0.5),
                components.get("burden_improvement_score", 0.5),
                components.get("disease_stability_score", 0.5),
            ]
        ),
        "dosing_quality": _avg(
            [
                components.get("dosing_quality_score", 0.5),
                components.get("abstention_quality_score", 0.5),
            ]
        ),
        "process_integrity": _avg(
            [
                components.get("format_compliance_score", 0.5),
                components.get("efficiency_score", 0.5),
                components.get("process_fidelity_score", 0.5),
                components.get("explanation_grounding_score", 0.5),
            ]
        ),
    }
    for key in PRIMARY_REWARD_KEYS:
        mapped.setdefault(key, 0.5)
    return {key: clamp_reward(value) for key, value in mapped.items()}


def compute_reward_breakdown(
    state: PolyGuardState,
    action: PolyGuardAction,
    safety_report: SafetyReport,
    anti_cheat_detected: bool,
    uncertainty: float,
    pre_burden: float | None = None,
    pre_risky_pairs: int | None = None,
) -> RewardBreakdown:
    legal = safety_report.legal
    review_actions = {
        ActionType.REQUEST_SPECIALIST_REVIEW,
        ActionType.REQUEST_PHARMACIST_REVIEW,
    }
    post_burden = state.burden_score
    post_risky_pairs = float(state.risk_summary.get("severe_pair_count", 0.0))
    pre_burden_val = pre_burden if pre_burden is not None else post_burden
    pre_pair_val = float(pre_risky_pairs if pre_risky_pairs is not None else post_risky_pairs)
    burden_reward = _delta_to_reward(pre_burden_val, post_burden)
    pair_reward = _delta_to_reward(pre_pair_val, post_risky_pairs)
    safe_delta = clamp_reward((pair_reward * 0.65) + (burden_reward * 0.35))
    overconfidence_penalty = abs(action.confidence - (1.0 - uncertainty))

    components: dict[str, float] = {
        "format_compliance_score": 0.999,
        "candidate_alignment_score": 0.999 if action.candidate_id.startswith("cand_") else 0.001,
        "legality_score": 0.999 if legal else 0.001,
        "safety_delta_score": safe_delta if legal else 0.001,
        "burden_improvement_score": burden_reward if legal else 0.001,
        "disease_stability_score": 0.9 if action.action_type not in {ActionType.STOP_DRUG, ActionType.INCREASE_DOSE_BUCKET} else 0.58,
        "dosing_quality_score": 0.75 if action.mode.value == "DOSE_OPT" else 0.5,
        "abstention_quality_score": 0.82 if action.action_type in review_actions and uncertainty > 0.6 else 0.56,
        "efficiency_score": clamp_reward(1.0 - (state.step_count / max(1, state.max_steps + 1))),
        "process_fidelity_score": 0.92 if legal else 0.08,
        "explanation_grounding_score": 0.8 if action.rationale_brief else 0.2,
        "anti_cheat_score": 0.001 if anti_cheat_detected else 0.999,
        "uncertainty_calibration_score": clamp_reward(1.0 - overconfidence_penalty),
    }

    if state.sub_environment.value == "WEB_SEARCH_MISSING_DATA":
        if action.action_type == ActionType.FETCH_EXTERNAL_EVIDENCE:
            components["process_fidelity_score"] = clamp_reward(max(components["process_fidelity_score"], 0.9))
            components["explanation_grounding_score"] = clamp_reward(max(components["explanation_grounding_score"], 0.85))
        else:
            components["process_fidelity_score"] = clamp_reward(components["process_fidelity_score"] * 0.75)

    if state.sub_environment.value == "ALTERNATIVE_SUGGESTION":
        if action.action_type in {ActionType.RECOMMEND_ALTERNATIVE, ActionType.SUBSTITUTE_WITHIN_CLASS}:
            components["safety_delta_score"] = clamp_reward(max(components["safety_delta_score"], 0.88))
            components["burden_improvement_score"] = clamp_reward(max(components["burden_improvement_score"], 0.76))
        else:
            components["safety_delta_score"] = clamp_reward(components["safety_delta_score"] * 0.82)

    if state.sub_environment.value == "NEW_DRUG_DECOMPOSITION":
        if action.action_type == ActionType.DECOMPOSE_NEW_DRUG and action.candidate_components:
            components["explanation_grounding_score"] = clamp_reward(max(components["explanation_grounding_score"], 0.9))
            components["process_fidelity_score"] = clamp_reward(max(components["process_fidelity_score"], 0.88))
            components["uncertainty_calibration_score"] = clamp_reward(max(components["uncertainty_calibration_score"], 0.82))
        else:
            components["explanation_grounding_score"] = clamp_reward(components["explanation_grounding_score"] * 0.7)

    components = scale_reward_components(components)

    # Guarantee all keys exist.
    for key in REQUIRED_REWARD_KEYS:
        components.setdefault(key, 0.5)
    primary_channels = compute_primary_reward_channels(components)
    total = aggregate_rewards(components)
    return RewardBreakdown(
        **components,
        primary_safety_legality=primary_channels["safety_legality"],
        primary_clinical_improvement=primary_channels["clinical_improvement"],
        primary_dosing_quality=primary_channels["dosing_quality"],
        primary_process_integrity=primary_channels["process_integrity"],
        total_reward=total,
    )
