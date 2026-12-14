#!/usr/bin/env bash
PIPE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-python}

MOD_KEY_FILE=${MOD_KEY_FILE:-$PIPE/.openai_moderation_key}
export PIPELINE_MODERATION_KEY_FILE=$MOD_KEY_FILE

LLM=${LLM:-Qwen/Qwen3-8B}
CLS_MODEL=${CLS_MODEL:-roberta-large}

GPU_GEN=${GPU_GEN:-1}
GPU_TARGET=${GPU_TARGET:-0}
TARGET_PORT=${TARGET_PORT:-8000}

WORK=${WORK:-$PIPE/work}
export PIPELINE_DATA_DIR=$WORK/raw
SPG=$PIPE/src/spg
CLS=$PIPE/src/classifier
INF=$PIPE/src/inference
D=$WORK/spg
MODEL=$WORK/model
CKPT=$WORK/classifier
EVAL=$WORK/eval
LOG=$WORK/logs
CLS_ROOT=${CLS_ROOT:-$CKPT}
GEN_ROOT=${GEN_ROOT:-$MODEL/sft_dpo}
mkdir -p "$WORK" "$LOG"

log() { echo "$(date '+%F %T') $*" | tee -a "$LOG/pipeline.log"; }
mod_env() {
  [[ -s "$MOD_KEY_FILE" ]] || { echo "Moderation key file not found or empty: $MOD_KEY_FILE" >&2; exit 1; }
  OPENAI_API_KEY="$(cat "$MOD_KEY_FILE")" "$@"
}
gen() { CUDA_VISIBLE_DEVICES=$GPU_GEN "$PY" "$SPG/generate.py" "$@"; }
