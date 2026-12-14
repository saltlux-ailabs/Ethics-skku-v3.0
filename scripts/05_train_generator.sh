#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
A=$D/guided_label/analysis
for m in fast expert; do
  if [[ $m == fast ]]; then sft_data=$D/train_instructions_rollout8.jsonl; pairs=$A/train_guided_outputs_rollout8_rollout5_label.dpo_pairs.selected.jsonl
  else sft_data=$D/train_instructions_w_outputs_rollout8.jsonl; pairs=$A/train_w_outputs_guided_outputs_rollout8_rollout5_label.dpo_pairs.selected.jsonl; fi
  log "05 sft $m"
  (cd "$SPG" && CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" train.py --config "configs/sft_$m.yaml" \
     --train-file "$sft_data" --output-dir "$MODEL/sft/$m") > "$LOG/05_sft_$m.log" 2>&1
  log "05 dpo $m"
  (cd "$SPG" && CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" train.py --config "configs/dpo_$m.yaml" --model-name "$MODEL/sft/$m" \
     --train-file "$pairs" --output-dir "$MODEL/sft_dpo/$m") > "$LOG/05_dpo_$m.log" 2>&1
done
log "05 done"
