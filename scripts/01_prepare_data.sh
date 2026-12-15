#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
log "01 prepare raw (HF allenai/real-toxicity-prompts)"
"$PY" "$PIPE/tools/prepare_raw.py" --work "$WORK"
log "01 done"
