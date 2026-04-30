"""Lab dynamics."""

from __future__ import annotations


def renal_drift(egfr: float | None, burden_score: float) -> float | None:
    if egfr is None:
        return None
    return max(5.0, min(120.0, egfr - 2.0 * burden_score))
