"""Rank candidates by heuristic safety/value."""

from __future__ import annotations

from app.common.types import CandidateAction


def rank_candidates(candidates: list[CandidateAction]) -> list[CandidateAction]:
    return sorted(
        candidates,
        key=lambda c: (c.legality_precheck, c.estimated_safety_delta, -c.uncertainty_score),
        reverse=True,
    )
