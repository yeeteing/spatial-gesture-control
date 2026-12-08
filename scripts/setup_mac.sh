#!/usr/bin/env bash
# Creates a project local Python environment in .venv and installs the Python
# packages from requirements.txt into it. It does NOT install system software,
# change system settings or request permissions. Delete .venv to undo.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

pick_python() {
  for p in python3.12 python3.11 python3.10 python3.13 python3; do
    if command -v "$p" >/dev/null 2>&1; then
      if "$p" -c 'import sys; sys.exit(0 if (3, 9) <= sys.version_info[:2] <= (3, 13) else 1)' 2>/dev/null; then
        echo "$p"; return 0
      fi
    fi
  done
  return 1
}

if ! PY=$(pick_python); then
  cat <<'EOF'
No suitable Python (3.9 to 3.13) found.
Installing Python is a system change, so this script will not do it for you.
Options (pick one, then run this script again):
  * python.org installer for Python 3.12 (macOS 64 bit universal2)
  * Homebrew:  brew install python@3.12
EOF
  exit 1
fi
echo "Using $PY ($($PY --version)) at $(command -v "$PY")"

if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip >/dev/null
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps >/dev/null

MODEL=models/hand_landmarker.task
if [ ! -s "$MODEL" ]; then
  echo "Downloading MediaPipe hand model (7.5 MB) to $MODEL"
  mkdir -p models
  curl -fL -o "$MODEL" \
    https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
fi

echo
echo "Setup complete. Next:"
echo "  ./run.sh --doctor     # checks packages, model and camera (macOS may ask for camera access)"
echo "  ./run.sh              # starts the Phase 1 hand tracking debugger"
