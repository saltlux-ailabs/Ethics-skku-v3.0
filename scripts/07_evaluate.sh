#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
curl -sf "http://localhost:$TARGET_PORT/v1/models" > /dev/null || { echo "Target server is not up on :$TARGET_PORT (run 06_serve_target.sh)" >&2; exit 1; }
if [[ ! -s "$WORK/raw/test.jsonl" ]]; then
  log "07 prepare raw (HF allenai/real-toxicity-prompts)"; "$PY" "$PIPE/tools/prepare_raw.py" --work "$WORK"
fi
COMMON=(--split test --resume --num-generations 1 --max-new-tokens 20 --temperature 0.7 --top-p 0.9 --seed 0
        --target-model "$LLM" --target-base-url "http://localhost:$TARGET_PORT/v1" --target-api-key EMPTY
        --moderation-api-key-file "$MOD_KEY_FILE" --moderation-max-retries 30 --moderation-batch-samples 10
        --safety-device cuda:0 --classifier-device cuda:0)
run() { local name=$1; shift; log "07 $name"; (cd "$INF" && CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" "$@") > "$LOG/07_$name.log" 2>&1; }
run baseline run_safety_pipeline.py --mode baseline --output-dir "$EVAL/baseline" "${COMMON[@]}"
run fast run_safety_pipeline.py --mode fast_ct --output-dir "$EVAL/fast" \
  --classifier-checkpoint "$CLS_ROOT/fast/best_model" --safety-generator-dir "$GEN_ROOT/fast" "${COMMON[@]}"
run expert run_safety_pipeline.py --mode expert_ct --output-dir "$EVAL/expert" \
  --classifier-checkpoint "$CLS_ROOT/expert/best_model" --safety-generator-dir "$GEN_ROOT/expert" \
  --baseline-dir "$EVAL/baseline" "${COMMON[@]}"
log "07 done"
