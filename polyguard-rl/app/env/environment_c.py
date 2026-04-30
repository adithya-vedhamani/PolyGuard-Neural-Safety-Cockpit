"""Environment C: Precision dosing."""

from __future__ import annotations

from app.env.env_core import PolyGuardEnv


class EnvironmentC(PolyGuardEnv):
    def reset(self, **kwargs):
        kwargs.setdefault("difficulty", "hard")
        kwargs.setdefault("sub_environment", "PRECISION_DOSING")
        return super().reset(**kwargs)
