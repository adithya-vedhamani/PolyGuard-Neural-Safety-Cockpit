"""API dependencies."""

from __future__ import annotations

from app.api.service import APIService

_SERVICE = APIService()


def get_service() -> APIService:
    return _SERVICE
