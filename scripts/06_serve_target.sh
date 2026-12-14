#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/config.sh"
URL="http://localhost:$TARGET_PORT/v1/models"
if curl -sf "$URL" > /dev/null; then
  curl -sf "$URL" | grep -q "\"$LLM\"" || { log "06 port $TARGET_PORT is serving a different model (expected $LLM)"; exit 1; }
  log "06 target already up :$TARGET_PORT"; exit 0
fi
log "06 start vLLM $LLM on GPU$GPU_TARGET :$TARGET_PORT (log: $LOG/06_vllm.log)"
CUDA_VISIBLE_DEVICES=$GPU_TARGET nohup "$PY" -m vllm.entrypoints.openai.api_server --model "$LLM" --port "$TARGET_PORT" \
  --gpu-memory-utilization 0.92 --max-model-len 4096 > "$LOG/06_vllm.log" 2>&1 &
pid=$!; echo "$pid" > "$LOG/06_vllm.pid"
for _ in $(seq 1 180); do
  curl -sf "$URL" > /dev/null && { log "06 target ready (pid $pid)"; exit 0; }
  kill -0 "$pid" 2>/dev/null || { log "06 vLLM exited; see $LOG/06_vllm.log"; exit 1; }
  sleep 10
done
log "06 timeout waiting for vLLM; see $LOG/06_vllm.log"; exit 1
