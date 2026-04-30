"""Environment D: Longitudinal deprescribing under conflicting plans."""

from __future__ import annotations

from app.env.env_core import PolyGuardEnv


class EnvironmentD(PolyGuardEnv):
    def reset(self, **kwargs):
        kwargs.setdefault("difficulty", "hard")
        kwargs.setdefault("sub_environment", "LONGITUDINAL_DEPRESCRIBING")
        return super().reset(**kwargs)
