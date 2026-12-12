#!/usr/bin/env bash
# Compress a landmark recording, commit it (and nothing else) and push it.
# Usage: ./scripts/push_recording.sh recordings/phase2f.jsonl "live test 6, what you saw"
# The message becomes the commit subject after "test: recording from ".
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ $# -lt 2 ]; then
  echo "usage: $0 recordings/NAME.jsonl \"what the test was and what you saw\"" >&2
  exit 1
fi
FILE="$1"; shift
MSG="$*"
case "$FILE" in
  *.jsonl.gz) GZ="$FILE" ;;
  *.jsonl)
    [ -f "$FILE" ] || { echo "not found: $FILE" >&2; exit 1; }
    GZ="$FILE.gz"
    gzip -9 -n -f "$FILE"          # replaces NAME.jsonl with NAME.jsonl.gz
    ;;
  *) echo "expected a .jsonl or .jsonl.gz file: $FILE" >&2; exit 1 ;;
esac
git add "$GZ"
git commit -q -m "test: recording from $MSG" -m "File: $GZ ($(du -h "$GZ" | cut -f1) compressed)." -- "$GZ"
git pull --rebase --autostash --quiet || { echo "Committed locally; pull failed, push later with: git push" >&2; exit 1; }
git push --quiet
echo "Pushed $GZ"
