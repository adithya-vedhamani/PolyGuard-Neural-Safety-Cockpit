"""Canonical CriticSafety agent module.

This file preserves required naming while reusing the current critic
implementation.
"""

from __future__ import annotations

from app.agents.critic_agent import CriticAgent as CriticSafetyAgent

__all__ = ["CriticSafetyAgent"]
