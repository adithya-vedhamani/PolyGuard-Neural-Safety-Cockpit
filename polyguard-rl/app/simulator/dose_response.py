"""Dose response proxy model."""

from __future__ import annotations


def dose_response_score(dose_level: float, target: float = 0.5) -> float:
    distance = abs(dose_level - target)
    return max(0.0, min(1.0, 1.0 - distance * 2))
