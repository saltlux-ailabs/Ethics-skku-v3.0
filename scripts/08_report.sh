#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
"$PY" "$PIPE/tools/score.py" --out-md "$EVAL/results.md" \
  --run Baseline="$EVAL/baseline" --run Fast="$EVAL/fast" --run Expert="$EVAL/expert"
log "08 done -> $EVAL/results.md"
