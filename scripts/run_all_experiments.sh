#!/usr/bin/env bash
# Generic launcher for Table 2 / Table 3 reproduction experiments.
# Each invocation runs: 1 LLM x 5 methods x 2 datasets, with sc=1 by default.
#
# Required environment variables:
#   LLM_BASE_URL          OpenAI-compatible base_url (e.g. https://api.deepseek.com)
#   LLM_API_KEY           API key for the LLM provider above
#   MODEL_NAME            LLM model name (e.g. deepseek-v4-flash)
#   OPENAI_API_KEY        OpenAI official key for text-embedding-3-large
#                         (or use OPENAI_EMBEDDING_API_KEY explicitly)
#
# Optional:
#   MODEL_CONTEXT_LIMIT   default 32000; DeepSeek API defaults to 64000
#   BIRD_DATA, TABFACT_DATA   override default dataset paths
#   TABFACT_STOP_AT       default 100
#   N_WORKER              default 1
#   MAX_ENCODE_CELL       default 1000 (the value used to pre-build db/)
#   TOP_K_BASELINE        top_k for RandSampling/TableSampling, default 30
#   TOP_K_TABLERAG        top_k for TableRAG/ReadSchema, default 5
#   EXP_TAG               output dir prefix; use different tags to keep multi-LLM runs isolated

set -u
cd "$(dirname "$0")/.."

: "${LLM_BASE_URL:?LLM_BASE_URL not set}"
: "${LLM_API_KEY:?LLM_API_KEY not set}"
: "${MODEL_NAME:?MODEL_NAME not set}"
: "${OPENAI_API_KEY:?OPENAI_API_KEY (for embedding) not set}"

# Embedding always goes to the official OpenAI endpoint
export OPENAI_EMBEDDING_BASE_URL="${OPENAI_EMBEDDING_BASE_URL:-https://api.openai.com/v1}"
export OPENAI_EMBEDDING_API_KEY="${OPENAI_EMBEDDING_API_KEY:-$OPENAI_API_KEY}"
# LLM solver routes through the configured proxy
export OPENAI_BASE_URL="$LLM_BASE_URL"

BIRD_DATA="${BIRD_DATA:-data/bird/minidev_single_full.jsonl}"
TABFACT_DATA="${TABFACT_DATA:-data/tabfact/test.jsonl}"
TABFACT_STOP_AT="${TABFACT_STOP_AT:-100}"
N_WORKER="${N_WORKER:-1}"
MAX_ENCODE_CELL="${MAX_ENCODE_CELL:-1000}"
TOP_K_BASELINE="${TOP_K_BASELINE:-30}"
TOP_K_TABLERAG="${TOP_K_TABLERAG:-5}"
EXP_TAG="${EXP_TAG:-repro}"   # output prefix; use distinct tags for multi-LLM comparisons

# Five methods. Mapping: paper-name -> (repo agent_type, top_k)
#   ReadTable        = PyReAct
#   ReadSchema       = ReadSchema
#   RandRowSampling  = RandSampling   (top_k=30)
#   RowColRetrieval  = TableSampling  (top_k=30)
#   TableRAG         = TableRAG       (top_k=5)
declare -a METHODS=(
  "ReadTable:PyReAct:$TOP_K_TABLERAG"
  "ReadSchema:ReadSchema:$TOP_K_TABLERAG"
  "RandRowSampling:RandSampling:$TOP_K_BASELINE"
  "RowColRetrieval:TableSampling:$TOP_K_BASELINE"
  "TableRAG:TableRAG:$TOP_K_TABLERAG"
)

run_one() {
  local task="$1" data_path="$2" stop_at="$3" method_pretty="$4" agent_type="$5" topk="$6"
  local log_dir="output/${EXP_TAG}_${task}_${method_pretty}"
  mkdir -p "$log_dir"
  echo "================================================================"
  echo " [run] task=$task  method=$method_pretty (agent=$agent_type)  top_k=$topk"
  echo "       data=$data_path  stop_at=$stop_at  log_dir=$log_dir"
  echo "================================================================"
  local stop_arg=""
  if [[ -n "$stop_at" ]]; then
    stop_arg="--stop_at $stop_at"
  fi
  python run.py \
    --dataset_path "$data_path" \
    --model_name "$MODEL_NAME" \
    --agent_type "$agent_type" \
    --embed_model_name "text-embedding-3-large" \
    --top_k "$topk" \
    --max_encode_cell "$MAX_ENCODE_CELL" \
    --sc 1 \
    --n_worker "$N_WORKER" \
    --log_dir "$log_dir" \
    --load_exist "${LOAD_EXIST:-False}" \
    $stop_arg 2>&1 | tee -a "$log_dir/run.log"
}

# ---------- Bird (full 86 samples) ----------
for entry in "${METHODS[@]}"; do
  IFS=':' read -r pretty agent topk <<< "$entry"
  run_one "bird" "$BIRD_DATA" "" "$pretty" "$agent" "$topk" || echo "[warn] $pretty on bird failed, continue"
done

# ---------- TabFact (first 100 samples) ----------
for entry in "${METHODS[@]}"; do
  IFS=':' read -r pretty agent topk <<< "$entry"
  run_one "tabfact" "$TABFACT_DATA" "$TABFACT_STOP_AT" "$pretty" "$agent" "$topk" || echo "[warn] $pretty on tabfact failed, continue"
done

echo "All experiments done. See output/${EXP_TAG}_*"
