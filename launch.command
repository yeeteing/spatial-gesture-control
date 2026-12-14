#!/usr/bin/env bash
# One click launcher. Double click this file in Finder, or use the Dock app made by
# scripts/make_launcher.sh. It runs inside Apple Terminal, so the camera and
# Accessibility permissions you already gave Terminal keep working.
#
# Steps: update from GitHub, set up or refresh .venv when needed, start gesture control live.
#   ./launch.command          main, the working version (fast forward only)
#   ./launch.command --test   the newest test/... branch, for trying a change before it
#                             goes into main (the "(test)" Dock app); back to main at the end
# Other arguments are passed on, e.g. ./launch.command --dry-run

# Switching branches replaces this file while bash is still reading it, so run from a copy.
if [ -z "${SGC_LAUNCH_COPY:-}" ]; then
  ROOT="$(cd "$(dirname "$0")" && pwd)"
  COPY="$(mktemp -t sgc_launch.XXXXXX)"
  cp "$0" "$COPY"
  SGC_LAUNCH_COPY="$COPY" SGC_ROOT="$ROOT" exec bash "$COPY" "$@"
fi
ROOT="$SGC_ROOT"
cd "$ROOT" || exit 1
rm -f "$SGC_LAUNCH_COPY"

TEST=0
if [ "${1:-}" = "--test" ]; then
  TEST=1
  shift
fi

pause_and_exit() {
  echo
  read -r -p "Press Return to close this window. " _ || true
  exit "${1:-0}"
}

echo "Spatial Gesture Control launcher$([ $TEST = 1 ] && echo ' (TEST)')"
echo "Folder: $ROOT"
echo

BRANCH=main
if command -v git >/dev/null 2>&1 && [ -d .git ]; then
  echo "Checking GitHub for the latest version..."
  if GIT_TERMINAL_PROMPT=0 git fetch --quiet --prune origin; then
    if [ $TEST = 1 ]; then
      BRANCH="$(git for-each-ref --sort=-committerdate --count=1 \
                 --format='%(refname:lstrip=3)' refs/remotes/origin/test/)"
      if [ -z "$BRANCH" ]; then
        echo "No test branch on GitHub right now; starting main instead."
        BRANCH=main
      fi
    fi
    if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
      echo "Local changes to project files; not switching or updating. Starting what is here."
    else
      [ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || git checkout --quiet "$BRANCH"
      if [ "$BRANCH" = main ]; then
        git merge --quiet --ff-only "origin/main" || echo "Could not fast forward main; starting what is here."
      else
        git reset --quiet --hard "origin/$BRANCH"     # test branches are rebuilt; take them as they are
      fi
    fi
    echo "Running $(git rev-parse --abbrev-ref HEAD): $(git log -1 --format='%h %s')"
  else
    echo "Could not reach GitHub (offline?). Starting the version already here."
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
trap ':' INT          # Control + C stops gesture control, not this launcher
./run.sh "${ARGS[@]}"
STATUS=$?
trap - INT
echo
echo "Gesture control ended (exit code $STATUS)."
if [ $TEST = 1 ] && [ "$(git rev-parse --abbrev-ref HEAD 2>/dev/null)" != main ]; then
  git checkout --quiet main && echo "Back on main (recordings are pushed from there)."
fi
pause_and_exit "$STATUS"
