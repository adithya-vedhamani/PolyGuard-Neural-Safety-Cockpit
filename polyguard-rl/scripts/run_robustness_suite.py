#!/usr/bin/env python3
"""Run robustness checks."""

from __future__ import annotations

import json
from pathlib import Path

from app.evaluation.robustness_eval import robustness_eval


def main() -> None:
    result = robustness_eval()
    root = Path(__file__).resolve().parents[1]
    out = root / "outputs" / "reports"
    out.mkdir(parents=True, exist_ok=True)
    (out / "robustness.json").write_text(json.dumps(result, ensure_ascii=True, indent=2), encoding="utf-8")
    print("robustness_done")


if __name__ == "__main__":
    main()
