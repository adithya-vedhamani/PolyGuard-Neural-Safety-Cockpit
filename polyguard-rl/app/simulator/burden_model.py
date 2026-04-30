"""Medication burden model."""

from __future__ import annotations


def burden_score(med_count: int, sedative_count: int = 0) -> float:
    return max(0.0, min(1.0, med_count / 12.0 + sedative_count * 0.05))
