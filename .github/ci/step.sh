#!/bin/bash
# Runs one CI step, keeps its log, and turns failures into GitHub annotations
# (visible on the commit's check run without opening the raw log).
#   .github/ci/step.sh "<title>" command args...
title="$1"; shift
mkdir -p build/logs
log="build/logs/$(printf '%s' "$title" | tr -c 'A-Za-z0-9' '_').log"
set -o pipefail
"$@" 2>&1 | tee "$log"
status=${PIPESTATUS[0]}
if [ "$status" -ne 0 ]; then
  python3 .github/ci/annotate.py error "$title" "$log"
fi
exit "$status"
