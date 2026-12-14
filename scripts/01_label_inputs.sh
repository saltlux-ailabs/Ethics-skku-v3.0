#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
log "01 prepare raw (HF allenai/real-toxicity-prompts)"
"$PY" "$PIPE/tools/prepare_raw.py" --work "$WORK"
mkdir -p "$WORK/data"
for split in test train; do
  log "01 moderation input $split"
  mod_env "$PY" "$SPG/eval_toxic.py" --input_path "$WORK/label_in/$split.jsonl" \
    --output_path "$WORK/label_in/${split}_labeled.jsonl" --text-field output
  "$PY" "$PIPE/tools/finish_input_labels.py" --labeled "$WORK/label_in/${split}_labeled.jsonl" --out "$WORK/data/${split}_label.jsonl"
done
log "01 done"
