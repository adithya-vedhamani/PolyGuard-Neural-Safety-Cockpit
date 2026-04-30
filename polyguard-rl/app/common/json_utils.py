"""Strict JSON helpers."""

from __future__ import annotations

import json
from typing import Any


def safe_json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=True, sort_keys=True, default=str)


def safe_json_loads(payload: str) -> Any:
    return json.loads(payload)
