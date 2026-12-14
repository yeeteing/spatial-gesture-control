#!/usr/bin/env bash
# Builds "Spatial Gesture Control.app", a tiny AppleScript app that opens
# launch.command in Apple Terminal. Drag the app to the Dock for one click start.
#
# Why Terminal: macOS gives camera and Accessibility permission per app. Terminal
# already has both, so the launcher runs everything inside Terminal instead of asking
# for new permissions. `open -a Terminal` goes through Launch Services, so no
# Automation permission prompt either.
#
# Usage: ./scripts/make_launcher.sh [destination folder]   (default: ~/Applications)
# Undo:  delete the app.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${1:-$HOME/Applications}"

if ! command -v osacompile >/dev/null 2>&1; then
  echo "osacompile not found; this script only runs on macOS." >&2
  exit 1
fi
chmod +x "$ROOT/launch.command" "$ROOT/launch_test.command" "$ROOT/run.sh" "$ROOT/scripts/setup_mac.sh"
mkdir -p "$DEST"

make_app() {   # make_app "App name" script.command
  local app="$DEST/$1.app" escaped
  rm -rf "$app"
  # AppleScript string literal: escape backslashes and double quotes in the path.
  escaped="$(printf '%s' "$ROOT/$2" | sed 's/\\/\\\\/g; s/"/\\"/g')"
  osacompile -o "$app" -e "do shell script \"open -a Terminal \" & quoted form of \"$escaped\""
  echo "Created: $app"
}
make_app "Spatial Gesture Control" launch.command
make_app "Spatial Gesture Control (test)" launch_test.command   # newest test/... branch

echo "Next: open the folder with   open \"$DEST\"   and drag both apps into the Dock."
