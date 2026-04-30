"""DDI event risk model."""

from __future__ import annotations


def ddi_risk_score(num_high_risk_pairs: int) -> float:
    return max(0.0, min(1.0, 0.2 + 0.15 * num_high_risk_pairs))
