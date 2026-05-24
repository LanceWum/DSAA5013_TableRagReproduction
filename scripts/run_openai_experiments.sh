#!/usr/bin/env bash
# Run 5 methods x 2 datasets = 10 experiments using the official OpenAI
# gpt-3.5-turbo-0125 model. This is the same LLM used by the paper, so this
# group isolates "dataset / sc / B" effects from "LLM capability" effects.
#
# Required env vars:
#   OPENAI_API_KEY   OpenAI official key (used both for the LLM and for the embedding)
#
# Optional:
#   N_WORKER         default 4 (OpenAI rate limit allows mild parallelism)
#   TABFACT_STOP_AT  default 100
#   MAX_ENCODE_CELL  default 1000
#   EXP_TAG          default openai
#   LOAD_EXIST       default False
#
# Usage:
#   export OPENAI_API_KEY="sk-..."
#   bash scripts/run_openai_experiments.sh

set -u
cd "$(dirname "$0")/.."

: "${OPENAI_API_KEY:?OPENAI_API_KEY not set}"

# Strictly clear any base_url that could hijack OpenAI calls back to a third party
unset OPENAI_BASE_URL
unset LLM_BASE_URL
unset LLM_API_KEY

# Force the official OpenAI provider even if model_name happens to look like a 'gpt' string
export MODEL_PROVIDER="openai"
export MODEL_NAME="${MODEL_NAME:-gpt-3.5-turbo-0125}"

# Embedding shares the same OpenAI key
export OPENAI_EMBEDDING_BASE_URL="https://api.openai.com/v1"
export OPENAI_EMBEDDING_API_KEY="$OPENAI_API_KEY"

export N_WORKER="${N_WORKER:-4}"
export TABFACT_STOP_AT="${TABFACT_STOP_AT:-100}"
export MAX_ENCODE_CELL="${MAX_ENCODE_CELL:-1000}"
export EXP_TAG="${EXP_TAG:-openai}"
export LOAD_EXIST="${LOAD_EXIST:-False}"

# run_all_experiments.sh requires LLM_BASE_URL/LLM_API_KEY; provide pseudo values to pass the :? check.
# Setting them to OpenAI's official endpoint is harmless because MODEL_PROVIDER=openai overrides routing.
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_API_KEY="$OPENAI_API_KEY"

echo "================================================================"
echo " OpenAI experiment configuration"
echo "   Model         : $MODEL_NAME"
echo "   Provider      : openai (forced)"
echo "   N_WORKER      : $N_WORKER"
echo "   EXP_TAG       : $EXP_TAG"
echo "   TabFact size  : $TABFACT_STOP_AT"
echo "================================================================"

# Note: run_all_experiments.sh sets OPENAI_BASE_URL=LLM_BASE_URL, which would normally route through
# openai_compatible. But because MODEL_PROVIDER=openai is set explicitly, agent/model.py prefers the
# official openai client. Embedding in retriever.py is hard-coded to https://api.openai.com/v1 so
# OPENAI_BASE_URL cannot hijack it.

exec bash scripts/run_all_experiments.sh
