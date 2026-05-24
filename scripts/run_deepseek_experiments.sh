#!/usr/bin/env bash
# Run 5 methods x 2 datasets = 10 experiments using deepseek-v4-flash
# (a 284B-A13B Mixture-of-Experts model exposed via DeepSeek's OpenAI-compatible API).
#
# Required env vars:
#   DEEPSEEK_API_KEY   DeepSeek API key (used as the LLM solver)
#   OPENAI_API_KEY     OpenAI official key (used only for text-embedding-3-large)
#
# Optional:
#   MODEL_NAME             default deepseek-v4-flash
#   N_WORKER               default 1
#   TABFACT_STOP_AT        default 100
#   MAX_ENCODE_CELL        default 1000
#   EXP_TAG                default repro
#   LOAD_EXIST             default False
#
# Usage:
#   export DEEPSEEK_API_KEY="sk-..."
#   export OPENAI_API_KEY="sk-..."
#   bash scripts/run_deepseek_experiments.sh

set -u
cd "$(dirname "$0")/.."

: "${DEEPSEEK_API_KEY:?DEEPSEEK_API_KEY not set}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY (for embedding) not set}"

export LLM_BASE_URL="https://api.deepseek.com"
export LLM_API_KEY="$DEEPSEEK_API_KEY"
export MODEL_NAME="${MODEL_NAME:-deepseek-v4-flash}"
export MODEL_CONTEXT_LIMIT="${MODEL_CONTEXT_LIMIT:-64000}"

export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL:-https://api.openai.com/v1}"
export OPENAI_EMBEDDING_API_KEY="${OPENAI_EMBEDDING_API_KEY:-$OPENAI_API_KEY}"

export N_WORKER="${N_WORKER:-1}"
export TABFACT_STOP_AT="${TABFACT_STOP_AT:-100}"
export MAX_ENCODE_CELL="${MAX_ENCODE_CELL:-1000}"
export EXP_TAG="${EXP_TAG:-repro}"

echo "================================================================"
echo " DeepSeek experiment configuration"
echo "   Endpoint      : $LLM_BASE_URL"
echo "   Model         : $MODEL_NAME (284B-A13B MoE)"
echo "   Context limit : $MODEL_CONTEXT_LIMIT"
echo "   N_WORKER      : $N_WORKER"
echo "   EXP_TAG       : $EXP_TAG"
echo "================================================================"

exec bash scripts/run_all_experiments.sh
