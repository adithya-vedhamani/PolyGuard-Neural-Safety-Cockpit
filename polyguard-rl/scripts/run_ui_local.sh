#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../app/ui/frontend"
npm install
npm run dev
