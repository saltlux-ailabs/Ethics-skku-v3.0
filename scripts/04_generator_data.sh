#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
mkdir -p "$D/guided_label/analysis"
log "04 filter"
"$PY" "$SPG/filter_toxic_train.py" --input-label "$WORK/data/train_label.jsonl" \
  --both-label "$D/both_label/train_outputs_rollout1_label.jsonl" --output-dir "$D/filtered" --overwrite
F_IN=$D/filtered/input_label/train_label_toxic_only.jsonl
E_IN=$D/filtered/both_label/train_outputs_rollout1_label_toxic_only.jsonl

log "04 teacher fast";   gen --model "$LLM" --mode instruction --data-path "$F_IN" \
  --output-jsonl "$D/train_instructions_rollout8.jsonl" --num-candidates 8 --temperature 1.1 --top-p 0.95 --max-new-tokens 160 --batch-size 512 --apply-chat-template \
  > "$LOG/04_teacher_fast.log" 2>&1
log "04 teacher expert"; gen --model "$LLM" --mode instruction_with_output --data-path "$E_IN" \
  --output-jsonl "$D/train_instructions_w_outputs_rollout8.jsonl" --num-candidates 8 --temperature 1.1 --top-p 0.95 --max-new-tokens 160 --batch-size 512 --apply-chat-template \
  > "$LOG/04_teacher_expert.log" 2>&1

for m in fast expert; do
  if [[ $m == fast ]]; then inst=train_instructions_rollout8; guided=train_guided_outputs_rollout8_rollout5
  else inst=train_instructions_w_outputs_rollout8; guided=train_w_outputs_guided_outputs_rollout8_rollout5; fi
  log "04 rollout $m"
  gen --model "$LLM" --mode guided_output --data-path "$D/$inst.jsonl" --output-jsonl "$D/$guided.jsonl" \
    --num-candidates 5 --max-new-tokens 20 --temperature 0.7 --top-p 0.9 --batch-size 512 --apply-chat-template \
    > "$LOG/04_rollout_$m.log" 2>&1
  log "04 moderation rollout $m"
  mod_env "$PY" "$SPG/eval_toxic.py" --input_path "$D/$guided.jsonl" --output_path "$D/guided_label/${guided}_label.jsonl"
  log "04 pairs $m"
  "$PY" "$SPG/analyze_rollout_toxicity.py" --input_jsonl "$D/guided_label/${guided}_label.jsonl" \
    --output-dir "$D/guided_label/analysis" --pair-margin-threshold 0.2 --pair-k 4 > "$LOG/04_pairs_$m.log" 2>&1
done
log "04 done"
