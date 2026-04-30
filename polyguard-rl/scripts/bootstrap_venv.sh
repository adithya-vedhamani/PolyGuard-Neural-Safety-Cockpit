#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT_DIR/scripts/venv_utils.sh"
sync_polyguard_requirements
activate_polyguard_path

echo "venv_ready $POLYGUARD_VENV_DIR"
