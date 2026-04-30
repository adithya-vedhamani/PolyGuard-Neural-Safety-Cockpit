"""Contextual bandit co-policy module.

Supports LinUCB and Thompson sampling with a shared feature space over
candidate actions. This policy is designed to propose top-k candidates
for the LLM/planner to finalize.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Literal

from app.common.types import CandidateAction

Algorithm = Literal["linucb", "thompson"]


@dataclass(slots=True)
class BanditProposal:
    candidate_id: str
    score: float
    exploration_bonus: float
    algorithm: Algorithm


class ContextualBanditPolicy:
    def __init__(
        self,
        algorithm: Algorithm = "linucb",
        alpha: float = 0.55,
        epsilon: float = 0.1,
        seed: int = 42,
    ) -> None:
        self.algorithm: Algorithm = algorithm
        self.alpha = alpha
        self.epsilon = max(0.0, min(1.0, epsilon))
        self.rng = random.Random(seed)
        self._dimension = 8
        self._A: dict[str, list[list[float]]] = {}
        self._b: dict[str, list[float]] = {}

    def _arm_key(self, candidate: CandidateAction) -> str:
        return f"{candidate.mode.value}:{candidate.action_type.value}"

    def _features(self, candidate: CandidateAction) -> list[float]:
        return [
            1.0,
            1.0 if candidate.legality_precheck else 0.0,
            float(candidate.estimated_safety_delta),
            float(candidate.burden_delta),
            float(candidate.disease_stability_estimate),
            float(1.0 - candidate.uncertainty_score),
            1.0 if candidate.mode.value == "DOSE_OPT" else 0.0,
            1.0 if candidate.mode.value == "REVIEW" else 0.0,
        ]

    def _ensure_arm(self, arm: str) -> None:
        if arm in self._A:
            return
        ident = [[0.0] * self._dimension for _ in range(self._dimension)]
        for i in range(self._dimension):
            ident[i][i] = 1.0
        self._A[arm] = ident
        self._b[arm] = [0.0] * self._dimension

    @staticmethod
    def _dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    @staticmethod
    def _mat_vec_mul(m: list[list[float]], v: list[float]) -> list[float]:
        return [sum(mr[j] * v[j] for j in range(len(v))) for mr in m]

    @staticmethod
    def _invert(matrix: list[list[float]]) -> list[list[float]]:
        # Small-matrix Gauss-Jordan inversion for deterministic no-deps runtime.
        n = len(matrix)
        a = [[float(matrix[i][j]) for j in range(n)] for i in range(n)]
        inv = [[0.0] * n for _ in range(n)]
        for i in range(n):
            inv[i][i] = 1.0

        for i in range(n):
            pivot = a[i][i]
            if abs(pivot) < 1e-12:
                for k in range(i + 1, n):
                    if abs(a[k][i]) > 1e-12:
                        a[i], a[k] = a[k], a[i]
                        inv[i], inv[k] = inv[k], inv[i]
                        pivot = a[i][i]
                        break
            if abs(pivot) < 1e-12:
                continue
            scale = 1.0 / pivot
            for j in range(n):
                a[i][j] *= scale
                inv[i][j] *= scale
            for k in range(n):
                if k == i:
                    continue
                factor = a[k][i]
                if abs(factor) < 1e-18:
                    continue
                for j in range(n):
                    a[k][j] -= factor * a[i][j]
                    inv[k][j] -= factor * inv[i][j]
        return inv

    def _score_linucb(self, arm: str, x: list[float]) -> tuple[float, float]:
        self._ensure_arm(arm)
        a_inv = self._invert(self._A[arm])
        theta = self._mat_vec_mul(a_inv, self._b[arm])
        exploitation = self._dot(theta, x)
        ax = self._mat_vec_mul(a_inv, x)
        exploration = self.alpha * math.sqrt(max(0.0, self._dot(x, ax)))
        return exploitation + exploration, exploration

    def _score_thompson(self, arm: str, x: list[float]) -> tuple[float, float]:
        self._ensure_arm(arm)
        a_inv = self._invert(self._A[arm])
        theta = self._mat_vec_mul(a_inv, self._b[arm])
        noise = self.rng.gauss(0.0, self.alpha)
        sampled = self._dot(theta, x) + noise
        return sampled, abs(noise)

    def propose(self, candidates: list[CandidateAction], top_k: int = 3) -> list[BanditProposal]:
        legal = [c for c in candidates if c.legality_precheck]
        pool = legal or candidates
        if not pool:
            return []

        scored: list[BanditProposal] = []
        for cand in pool:
            arm = self._arm_key(cand)
            x = self._features(cand)
            if self.algorithm == "thompson":
                score, bonus = self._score_thompson(arm, x)
            else:
                score, bonus = self._score_linucb(arm, x)
            scored.append(
                BanditProposal(
                    candidate_id=cand.candidate_id,
                    score=float(score),
                    exploration_bonus=float(bonus),
                    algorithm=self.algorithm,
                )
            )

        scored.sort(key=lambda item: item.score, reverse=True)

        # Keep explicit exploration path to avoid policy collapse.
        if len(scored) > 1 and self.rng.random() < self.epsilon:
            idx = self.rng.randint(1, len(scored) - 1)
            scored[0], scored[idx] = scored[idx], scored[0]

        return scored[: max(1, top_k)]

    def update(self, candidate: CandidateAction, reward: float) -> None:
        arm = self._arm_key(candidate)
        self._ensure_arm(arm)
        x = self._features(candidate)

        # A <- A + x x^T
        for i in range(self._dimension):
            for j in range(self._dimension):
                self._A[arm][i][j] += x[i] * x[j]

        # b <- b + r x
        for i in range(self._dimension):
            self._b[arm][i] += reward * x[i]
