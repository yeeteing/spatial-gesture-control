#!/usr/bin/env bash
# Test launcher: runs the newest test/... branch (see launch.command --test).
exec "$(cd "$(dirname "$0")" && pwd)/launch.command" --test "$@"
