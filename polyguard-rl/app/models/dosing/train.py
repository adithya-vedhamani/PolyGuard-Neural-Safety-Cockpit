"""Canonical dosing model training entrypoint."""

from __future__ import annotations

from app.models.dosing.train_supervised import train_dosing_surrogate

__all__ = ["train_dosing_surrogate"]
