#!/usr/bin/env bash
# Run 5 methods x 2 datasets = 10 experiments using a locally-deployed
# Qwen3.6-27B model served by LM Studio (OpenAI-compatible Server).
#
# Required env vars:
#   LM_STUDIO_URL    full base_url, e.g. http://<LM_STUDIO_HOST>:<PORT>/v1
#   LM_STUDIO_MODEL  model id from LM Studio (case-sensitive, must match /v1/models output)
#   OPENAI_API_KEY   OpenAI official key (used only for text-embedding-3-large)
#
# Optional:
#   LM_STUDIO_API_KEY        any non-empty string works for LM Studio (default: lm-studio)
#   QWEN_CONTEXT_LIMIT       Qwen3 context length set in LM Studio (32000 / 65536 / 131072 ...)
#   N_WORKER                 default 1 (local inference must run serially)
#   TABFACT_STOP_AT          default 100
#   MAX_ENCODE_CELL          default 1000
#   EXP_TAG                  default qwen
#
# Usage:
#   export LM_STUDIO_URL="http://<LM_STUDIO_HOST>:<PORT>/v1"
#   export LM_STUDIO_MODEL="qwen/qwen3.6-27b"
#   export OPENAI_API_KEY="sk-..."
#   bash scripts/run_qwen_experiments.sh

set -u
cd "$(dirname "$0")/.."

: "${LM_STUDIO_URL:?LM_STUDIO_URL not set, e.g. http://<LM_STUDIO_HOST>:<PORT>/v1}"
: "${LM_STUDIO_MODEL:?LM_STUDIO_MODEL not set, run scripts/list_lmstudio_models.py to discover}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY (for embedding) not set}"

export LLM_BASE_URL="$LM_STUDIO_URL"
export LLM_API_KEY="${LM_STUDIO_API_KEY:-lm-studio}"
export MODEL_NAME="$LM_STUDIO_MODEL"
export MODEL_CONTEXT_LIMIT="${QWEN_CONTEXT_LIMIT:-32000}"
export N_WORKER="${N_WORKER:-1}"
export TABFACT_STOP_AT="${TABFACT_STOP_AT:-100}"
export MAX_ENCODE_CELL="${MAX_ENCODE_CELL:-1000}"
export EXP_TAG="${EXP_TAG:-qwen}"

# Embedding always uses the official OpenAI endpoint
export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL:-https://api.openai.com/v1}"
export OPENAI_EMBEDDING_API_KEY="${OPENAI_EMBEDDING_API_KEY:-$OPENAI_API_KEY}"

echo "================================================================"
echo " Qwen experiment configuration"
echo "   LM Studio URL : $LM_STUDIO_URL"
echo "   Model         : $LM_STUDIO_MODEL"
echo "   Context limit : $MODEL_CONTEXT_LIMIT"
echo "   N_WORKER      : $N_WORKER (local inference should be 1)"
echo "   EXP_TAG       : $EXP_TAG"
echo "================================================================"

# Health check: make sure LM Studio is reachable and a model is loaded
python scripts/list_lmstudio_models.py --base_url "$LM_STUDIO_URL" --api_key "$LLM_API_KEY" || {
  echo "[FATAL] LM Studio is unreachable or no model is loaded. Open LM Studio, load a model and start the Server first."
  exit 1
}

# Reuse the generic launcher
exec bash scripts/run_all_experiments.sh
