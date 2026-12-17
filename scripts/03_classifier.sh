#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
train_one() {
  local track=$1 label=$2 tmode=$3 seed=$4 test=$5
  local split_dir=$WORK/classifier_split/$track out=$CKPT/$track
  log "03 split $track"
  "$PY" "$CLS/split_multilabel_dataset.py" --input-file "$label" --text-mode "$tmode" --output-dir "$split_dir" --seed 42
  log "03 train $track seed=$seed"
  CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" "$CLS/train_multilabel.py" --train-file "$split_dir/train.jsonl" --val-file "$split_dir/val.jsonl" \
    --model-name "$CLS_MODEL" --focal-gamma 2 --seed "$seed" --gpu 0 --num-workers 0 --batch-size 16 --epochs 5 \
    --output-dir "$out" --latest-run-file "$out/latest_run.txt" > "$LOG/03_train_$track.log" 2>&1
  local best="$(cat "$out/latest_run.txt")/best_model"
  ln -sfn "$best" "$out/best_model"
  log "03 tune thresholds $track"
  CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" "$CLS/tune_thresholds.py" --checkpoint "$best" --val-file "$split_dir/val.jsonl" --text-mode "$tmode" --gpu 0 \
    > "$LOG/03_thresholds_$track.log" 2>&1
  log "03 eval test $track"
  CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" "$CLS/evaluate_multilabel.py" --checkpoint "$best" --test-file "$test" --text-mode "$tmode" --gpu 0 \
    > "$LOG/03_eval_$track.log" 2>&1
}
train_one fast   "$WORK/data/train_cont_label.jsonl" input 42 "$WORK/data/test_cont_label.jsonl"
train_one expert "$WORK/data/train_cont_label.jsonl" both  42 "$WORK/data/test_cont_label.jsonl"
log "03 done"
