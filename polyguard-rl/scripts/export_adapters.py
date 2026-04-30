#!/usr/bin/env python3
"""Export adapter artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "checkpoints" / "adapters"
    out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_manifest.json").write_text(
        json.dumps({"adapters": ["sft", "planner_grpo", "dosing_grpo"]}, ensure_ascii=True, indent=2),
        encoding="utf-8",
    )
    print("adapters_exported")


if __name__ == "__main__":
    main()
