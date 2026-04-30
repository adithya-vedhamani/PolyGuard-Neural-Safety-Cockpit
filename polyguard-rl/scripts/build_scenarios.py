#!/usr/bin/env python3
"""Build easy/medium/hard scenario libraries."""

from __future__ import annotations

from pathlib import Path

from app.simulator.scenario_generator import build_scenario_library


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    build_scenario_library(root=root, easy=100, medium=200, hard=200, seed=42)
    print("scenario_library_ready")


if __name__ == "__main__":
    main()
