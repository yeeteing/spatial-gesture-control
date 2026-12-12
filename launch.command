#!/usr/bin/env bash
# One click launcher. Double click this file in Finder, or use the Dock app made by
# scripts/make_launcher.sh. It runs inside Apple Terminal, so the camera and
# Accessibility permissions you already gave Terminal keep working.
#
# Steps: pull the latest version from GitHub (fast forward only, never overwrites your
# changes), set up or refresh .venv when needed, then start gesture control live.
# Extra arguments are passed on, e.g. ./launch.command --dry-run
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT" || exit 1

pause_and_exit() {
  echo
  read -r -p "Press Return to close this window. " _ || true
  exit "${1:-0}"
}

echo "Spatial Gesture Control launcher"
echo "Folder: $ROOT"
echo

if command -v git >/dev/null 2>&1 && [ -d .git ]; then
  echo "Checking GitHub for the latest version..."
  if GIT_TERMINAL_PROMPT=0 git pull --ff-only --quiet; then
    echo "Up to date: $(git log -1 --format='%h %s')"
  else
    echo "Could not update (offline, or local changes). Starting the version already here."
  fi
else
  echo "Not a git checkout, skipping the update."
fi
echo

REQ_HASH="$(shasum requirements.txt pyproject.toml 2>/dev/null | shasum | cut -c1-40)"
STAMP=".venv/.launcher_requirements"
if [ ! -x .venv/bin/python ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$REQ_HASH" ]; then
  echo "Setting up the Python environment (first run or new requirements)..."
  if ./scripts/setup_mac.sh; then
    echo "$REQ_HASH" > "$STAMP"
  else
    echo "Setup failed, see the messages above."
    pause_and_exit 1
  fi
  echo
fi

ARGS=("$@")
if [ ${#ARGS[@]} -eq 0 ]; then
  ARGS=(--live)
fi
echo "Starting: ./run.sh ${ARGS[*]}"
echo "Emergency stop: Control + Option + Command.  Quit: Control + C in this window."
echo
./run.sh "${ARGS[@]}"
STATUS=$?
echo
echo "Gesture control ended (exit code $STATUS)."
pause_and_exit "$STATUS"
