#!/usr/bin/env bash
# Read only inspection of this Mac for the Spatial Gesture Control project.
# It changes nothing, installs nothing and does not open the camera.
# Output is also saved to reports/mac_environment.txt so you can paste it back.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/reports/mac_environment.txt"
mkdir -p "$ROOT/reports"

section() { printf '\n== %s\n' "$1"; }

{
  echo "Spatial Gesture Control: Mac environment report"
  echo "generated: $(date)"

  section "Hardware"
  system_profiler SPHardwareDataType 2>/dev/null \
    | grep -E "Model Name|Model Identifier|Chip|Processor Name|Processor Speed|Total Number of Cores|Memory:" \
    | sed 's/^ *//'
  echo "architecture: $(uname -m)"
  if [ "$(sysctl -n sysctl.proc_translated 2>/dev/null)" = "1" ]; then
    echo "WARNING: this shell runs under Rosetta (x86_64 emulation). Use a native arm64 terminal."
  fi

  section "macOS"
  sw_vers

  section "Memory pressure"
  memory_pressure 2>/dev/null | grep -E "System-wide memory free percentage" || vm_stat | head -5

  section "Displays"
  system_profiler SPDisplaysDataType 2>/dev/null \
    | grep -E "^ {8}[^ ].*:$|Resolution|UI Looks like|Main Display|Mirror|Connection Type" | sed 's/^ *//'

  section "Cameras"
  system_profiler SPCameraDataType 2>/dev/null | sed 's/^ *//' | grep -v '^$' || echo "none reported"

  section "Python interpreters"
  for p in python3.13 python3.12 python3.11 python3.10 python3.9 python3; do
    if command -v "$p" >/dev/null 2>&1; then
      printf '%-11s %-45s %s\n' "$p" "$(command -v "$p")" "$("$p" --version 2>&1)"
    fi
  done
  if ! xcode-select -p >/dev/null 2>&1; then
    echo "(Command Line Tools not installed; /usr/bin/python3 is only an installer stub)"
  fi

  section "Developer tools"
  echo "Command Line Tools: $(xcode-select -p 2>/dev/null || echo 'not installed')"
  for t in brew git uv pyenv conda code; do
    if command -v "$t" >/dev/null 2>&1; then
      printf '%-7s %s\n' "$t" "$("$t" --version 2>/dev/null | head -1)"
    else
      printf '%-7s not found\n' "$t"
    fi
  done

  section "Terminal"
  echo "TERM_PROGRAM=${TERM_PROGRAM:-unknown}   (this app is the one macOS asks for camera access)"
  echo "shell: $SHELL"

  section "Permissions"
  echo "Camera and Accessibility grants are stored in a protected database that this script"
  echo "does not read. Camera access is checked by:  ./run.sh --doctor"
  echo "Accessibility is not needed until Phase 2 (cursor control)."
} 2>&1 | tee "$OUT"

echo
echo "Saved to $OUT"
