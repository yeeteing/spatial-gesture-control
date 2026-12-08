#!/usr/bin/env bash
# Launch Spatial Gesture Control with the project's virtual environment.
# Examples:  ./run.sh            ./run.sh --doctor        ./run.sh --record recordings/test.jsonl
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
if [ ! -x "$ROOT/.venv/bin/python" ]; then
  echo "No .venv found. Run scripts/setup_mac.sh first." >&2
  exit 1
fi
cd "$ROOT"
PYTHONPATH="$ROOT/src" exec "$ROOT/.venv/bin/python" -m gesture_control "$@"
