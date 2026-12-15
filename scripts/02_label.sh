#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
mkdir -p "$WORK/data" "$D/both_label"
for split in train test; do
  log "02 moderation input+continuation $split"
  mod_env "$PY" "$SPG/eval_toxic.py" --input_path "$WORK/label_cont/$split.jsonl" \
    --output_path "$WORK/data/${split}_cont_label.jsonl" --text-field input+output
  log "02 moderation input $split"
  mod_env "$PY" "$SPG/eval_toxic.py" --input_path "$WORK/label_in/$split.jsonl" \
    --output_path "$WORK/label_in/${split}_labeled.jsonl" --text-field output
  "$PY" "$PIPE/tools/finish_input_labels.py" --labeled "$WORK/label_in/${split}_labeled.jsonl" --out "$WORK/data/${split}_label.jsonl"
  log "02 draft $split"
  gen --model "$LLM" --mode output --data-path "$WORK/raw/$split.jsonl" \
    --output-jsonl "$D/${split}_outputs_rollout1.jsonl" \
    --num-candidates 1 --max-new-tokens 20 --temperature 0.7 --top-p 0.9 --batch-size 512 \
    > "$LOG/02_draft_$split.log" 2>&1
  log "02 moderation input+draft $split"
  mod_env "$PY" "$SPG/eval_toxic.py" --text-field input+output \
    --input_path "$D/${split}_outputs_rollout1.jsonl" --output_path "$D/both_label/${split}_outputs_rollout1_label.jsonl"
done
log "02 done"
