"""Reward scaling in strict [0.001, 0.999]."""

from __future__ import annotations

from typing import Mapping

from app.common.constants import DEFAULT_REWARD_WEIGHTS
from app.common.normalization import clamp_reward


def scale_reward_components(components: Mapping[str, float]) -> dict[str, float]:
    return {k: clamp_reward(v) for k, v in components.items()}


def aggregate_rewards(components: Mapping[str, float], weights: Mapping[str, float] | None = None) -> float:
    if not components:
        return clamp_reward(0.5)
    use_weights = dict(weights or DEFAULT_REWARD_WEIGHTS)
    weighted_sum = 0.0
    denom = 0.0
    for key, value in components.items():
        w = use_weights.get(key, 0.0)
        weighted_sum += w * clamp_reward(value)
        denom += w
    if denom <= 0.0:
        return clamp_reward(sum(clamp_reward(v) for v in components.values()) / len(components))
    return clamp_reward(weighted_sum / denom)
