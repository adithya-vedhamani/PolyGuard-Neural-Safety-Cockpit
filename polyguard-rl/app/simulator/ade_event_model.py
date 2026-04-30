"""ADE event risk proxy."""

from __future__ import annotations


def ade_risk_proxy(ddi_risk: float, frailty_score: float) -> float:
    return max(0.0, min(1.0, 0.6 * ddi_risk + 0.4 * frailty_score))
