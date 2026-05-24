# Reproduction guide: API, tokenizer and provider routing

This is a quick reference for the runtime configuration used by every
experiment in this repo. For dataset construction details see
[`LOCAL_CHANGES.md`](LOCAL_CHANGES.md); for the consolidated experimental
report see [`REPRODUCTION_REPORT.md`](REPRODUCTION_REPORT.md).

---

## 1. Environment

This fork uses **uv** (https://github.com/astral-sh/uv) instead of conda.

```bash
# install uv (one-off, mac/linux)
curl -LsSf https://astral.sh/uv/install.sh | sh

# create a Python 3.10 venv at ./.venv
uv venv --python 3.10 .venv
source .venv/bin/activate

# install API-only dependencies (no vLLM, no torch)
uv pip install -r requirements-api.txt
```

---

## 2. The three LLM backends

Three OpenAI-compatible backends are supported out of the box. Pick whichever
you have credentials for.

### 2.1 DeepSeek (`deepseek-v4-flash`, 284B-A13B MoE)

```bash
export OPENAI_API_KEY="<openai key, used for embedding only>"
export DEEPSEEK_API_KEY="<deepseek key>"

bash scripts/run_deepseek_experiments.sh
# default EXP_TAG=repro, default MODEL_NAME=deepseek-v4-flash
```

Internals: the launcher exports

```
LLM_BASE_URL=https://api.deepseek.com
LLM_API_KEY=$DEEPSEEK_API_KEY
MODEL_NAME=deepseek-v4-flash
MODEL_CONTEXT_LIMIT=64000
```

`agent/model.py` then takes the `openai_compatible` provider path and treats
the DeepSeek endpoint as a drop-in OpenAI server.

### 2.2 Qwen3.6-27B served by LM Studio

```bash
# Discover the model id LM Studio is currently serving
python scripts/list_lmstudio_models.py --base_url http://<host>:<port>/v1

export OPENAI_API_KEY="<openai key, embedding only>"
export LM_STUDIO_URL="http://<host>:<port>/v1"
export LM_STUDIO_MODEL="qwen/qwen3.6-27b"

bash scripts/run_qwen_experiments.sh
# default EXP_TAG=qwen
```

Internals:

```
LLM_BASE_URL=$LM_STUDIO_URL
LLM_API_KEY=lm-studio
MODEL_NAME=$LM_STUDIO_MODEL
MODEL_CONTEXT_LIMIT=32000      # change with QWEN_CONTEXT_LIMIT
N_WORKER=1                      # local inference must be serial
```

### 2.3 OpenAI gpt-3.5-turbo-0125 (paper baseline)

```bash
export OPENAI_API_KEY="<openai key, used for both LLM and embedding>"
bash scripts/run_openai_experiments.sh
# default EXP_TAG=openai, MODEL_NAME=gpt-3.5-turbo-0125
```

This launcher unsets any leaked `OPENAI_BASE_URL` and sets
`MODEL_PROVIDER=openai`, which forces `agent/model.py` to use the official
OpenAI client even if your shell still has a third-party proxy URL exported.

---

## 3. Tokenizer notes

`agent/model.py` resolves a tokenizer in this order:

1. `tiktoken.encoding_for_model(model_name)` — works for GPT models.
2. On `KeyError`, falls back to `tiktoken.get_encoding("cl100k_base")`.

The token count is only used for context-window accounting, so a few-percent
estimation error does not affect Table 2 / Table 3 accuracy. **You do not
need to swap chat tokenizers when changing the LLM** as long as you stay on
this API path.

If you ever switch to vLLM, you *will* need the matching HuggingFace
tokenizer; that is outside the scope of this fork.

---

## 4. Embedding routing safety

`agent/retriever.py` builds `OpenAIEmbeddings` with an explicit base URL
(`https://api.openai.com/v1` by default). This is essential because the LLM
launcher scripts often set `OPENAI_BASE_URL` to a non-OpenAI endpoint
(DeepSeek, LM Studio, ...). Without the explicit pin, all embedding traffic
would be silently routed to that endpoint and either fail or return
zero-vectors.

If you genuinely need a different embedding endpoint, set
`OPENAI_EMBEDDING_BASE_URL` and `OPENAI_EMBEDDING_API_KEY`.

---

## 5. Robustness: the `LLM_REQUEST_TIMEOUT` patch

LM Studio occasionally socket-hangs on long prompts (we hit this at sample 60
of the Qwen + ReadSchema run on a 56822×74 table). To make the launcher
recover instead of hanging the whole batch, every LLM call is wrapped in a
timeout (default 90 s):

```bash
export LLM_REQUEST_TIMEOUT=90
```

On timeout the call returns the literal string `[LLM_ERROR] timeout`. The
ReAct loop interprets this as one failed step, eventually hits `max_depth`
and writes a `result.json` for that sample with `accuracy=0`. The next
launcher invocation with `--load_exist=True` will skip already-completed
samples and only retry failed ones.

---

## 6. Worker count

| Backend | Recommended `N_WORKER` |
|---|---:|
| OpenAI cloud | 4 (default in `run_openai_experiments.sh`) |
| DeepSeek cloud | 1-2 (the API rate limit is tighter than OpenAI) |
| LM Studio local | **1** (local GPU/CPU is the bottleneck; parallelism only adds latency) |

You can override with `N_WORKER=…`.

---

## 7. Common pitfalls

1. **`OPENAI_BASE_URL` left over from a previous shell**. If your previous
   experiment was DeepSeek and you start an OpenAI run in the same shell, the
   embedding *and* the LLM may both hit DeepSeek. The OpenAI launcher script
   already calls `unset` on every relevant variable; if you launch
   `run_all_experiments.sh` directly, do the unset yourself.
2. **Path must contain `bird` or `tabfact`**. `run.py` / `build_db.py` switch
   prompts and evaluators based on substring matching of `--dataset_path`.
3. **Forgetting to rebuild `db/` after changing `--max_encode_cell`**. The
   embedding index is keyed by the cell budget; mismatched budgets between
   `build_db.py` and `run.py` cause silent retrieval misses.
