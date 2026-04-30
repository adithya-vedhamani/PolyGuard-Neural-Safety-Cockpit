"""Generation helper placeholders."""

from __future__ import annotations

import json

from app.common.types import PolyGuardAction


def generate_structured_action(action: PolyGuardAction) -> str:
    return json.dumps(action.model_dump(mode="json"), ensure_ascii=True)
