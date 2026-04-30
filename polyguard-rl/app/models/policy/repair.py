"""Policy output repair utilities."""

from __future__ import annotations

from app.common.enums import ActionType, DecisionMode, DoseBucket
from app.common.normalization import clamp_reward

KNOWN_KEYS = {
    "mode",
    "action_type",
    "target_drug",
    "replacement_drug",
    "dose_bucket",
    "taper_days",
    "monitoring_plan",
    "candidate_id",
    "confidence",
    "rationale_brief",
}


def repair_partial_decision(payload: dict) -> dict:
    repaired = {k: v for k, v in dict(payload).items() if k in KNOWN_KEYS}
    repaired.setdefault("mode", DecisionMode.ABSTAIN_REVIEW.value)
    if repaired.get("mode") == DecisionMode.ABSTAIN_REVIEW.value:
        repaired["mode"] = DecisionMode.REVIEW.value
    repaired.setdefault("action_type", ActionType.REQUEST_SPECIALIST_REVIEW.value)
    repaired.setdefault("target_drug", None)
    repaired.setdefault("replacement_drug", None)
    repaired.setdefault("dose_bucket", DoseBucket.NA.value)
    repaired.setdefault("taper_days", None)
    repaired.setdefault("monitoring_plan", None)
    repaired.setdefault("candidate_id", "cand_repair")
    repaired.setdefault("rationale_brief", "repair_fallback")

    candidate_id = str(repaired.get("candidate_id", "cand_repair")).strip()
    if not candidate_id.startswith("cand_"):
        candidate_id = f"cand_{candidate_id or 'repair'}"
    repaired["candidate_id"] = candidate_id

    try:
        confidence = float(repaired.get("confidence", 0.5))
    except Exception:  # noqa: BLE001
        confidence = 0.5
    repaired["confidence"] = clamp_reward(confidence)

    if repaired.get("taper_days") in {"", "null", "None"}:
        repaired["taper_days"] = None
    if repaired.get("target_drug") in {"", "null", "None"}:
        repaired["target_drug"] = None
    if repaired.get("replacement_drug") in {"", "null", "None"}:
        repaired["replacement_drug"] = None
    if repaired.get("monitoring_plan") in {"", "null", "None"}:
        repaired["monitoring_plan"] = None
    return repaired
