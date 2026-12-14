#!/usr/bin/env bash
set -euo pipefail; source "$(dirname "$0")/../scripts/config.sh"
bash "$PIPE/scripts/06_serve_target.sh"
CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" "$PIPE/demo/server.py" --target-model "$LLM" \
  --target-base-url "http://localhost:$TARGET_PORT/v1" --moderation-api-key-file "$MOD_KEY_FILE" \
  --classifier-root "$CLS_ROOT" --generator-root "$GEN_ROOT" "$@"
