# Local changes — what is new in this fork

This document records every modification made on top of the upstream
[Google TableRAG codebase](https://github.com/google-research/google-research/tree/master/table_rag),
covering: (1) dataset alignment, (2) Python environment, (3) source-code
patches, and (4) added scripts and reports.

The original `README.md` is kept untouched and shipped as `README_ORIGINAL.md`
for reference.

---

## 1. Background and dataset choice

### 1.1 The official datasets are not downloadable

The upstream README links to `bird_qa.tar.gz` / `arcade_qa.tar.gz` which have
been broken for a long time. The repo itself ships **no** jsonl data.

### 1.2 Why we cannot use BIRD text-to-SQL directly

The paper's **BirdQA** is a *converted subset* of BIRD-SQL — 308 single-table
question–answer pairs — not the public BIRD text-to-SQL benchmark which uses
multi-table SQLite databases and SQL labels. So we cannot feed the official
BIRD package into this codebase as-is.

### 1.3 Datasets shipped here

| Task | Where | Recommended artefact |
|---|---|---|
| **TabFact** (default Yes/No fact-verification) | [`TabFact_transform/README.md`](TabFact_transform/README.md) | `data/tabfact/test.jsonl` |
| **Bird** (single-table QA, string answer) | [`Bird_transform/README.md`](Bird_transform/README.md) | `data/bird/minidev_single_full.jsonl` |

TabFact is the easiest pipeline to smoke-test; Bird mirrors the paper's
single-table QA setup and is the basis of all our Table 2 / Table 3 numbers.

---

## 2. Project layout (each dataset stays in its own corner)

The raw source data and conversion tools live **inside** the per-task
`*_transform/` directories. Only the converted jsonl files are copied into
`data/` (the path must contain the substring `tabfact` or `bird`).

```
table_rag/
├── TabFact_transform/              # TabFact: official repo + conversion + output/
│   ├── data/Table-Fact-Checking/   # git clone + git lfs pull
│   ├── scripts/tabfact_to_jsonl.py
│   └── output/*.jsonl
├── Bird_transform/                 # BIRD Mini-Dev: raw data + conversion + output/
│   ├── data/BIRD/MINIDEV/
│   ├── scripts/bird_single_to_jsonl.py
│   └── output/*.jsonl
├── data/tabfact/                   # consumed by build_db.py / run.py
│   └── test.jsonl                  # full test split (~12779 rows)
├── data/bird/                      # consumed by build_db.py / run.py
│   └── minidev_single_full.jsonl
├── db/                             # produced by build_db.py (regeneratable)
├── output/                         # produced by run.py (regeneratable)
├── LOCAL_CHANGES.md                # this file
└── requirements-api.txt            # API-only dependency list (no vLLM)
```

### 2.1 jsonl single-row schema (required by TableRAG)

```json
{
  "statement": "natural-language statement (TabFact: a fact to verify)",
  "label": 1,
  "table_caption": "table title",
  "table_id": "2-1570274-4.html",
  "table_text": [
    ["col1", "col2"],
    ["v1", "v2"]
  ]
}
```

- `label`: TabFact uses 0 (refute) / 1 (support); Bird uses a string answer.
- The path passed to `--dataset_path` MUST contain `tabfact` or `bird`,
  otherwise `run.py` / `build_db.py` cannot pick the right task adapter.

### 2.2 Building TabFact jsonl

See [`TabFact_transform/README.md`](TabFact_transform/README.md): clone the
official repo, `git lfs pull`, run the conversion script, copy the output to
`data/tabfact/`.

---

## 3. Source-code patches over upstream

### 3.1 `utils/load_data.py` — fix `stop_at=-1` losing the last row

**Bug**: the original code is `all_lines = all_lines[:stop_at]`. With the
default `stop_at=-1` this becomes `all_lines[:-1]`, **dropping the last row**.

**Fix** (around line 26-27):

```python
# before
all_lines = all_lines[:stop_at]

# after
if stop_at > 0:
    all_lines = all_lines[:stop_at]
```

**Effect**: with the default `stop_at=-1` the loader now returns *every* row,
matching the comment.

### 3.2 `agent/retriever.py` — LangChain new-version import compatibility

**Problem**: under LangChain 1.x + `langchain-community`, the legacy paths
`langchain.docstore.document` and `langchain.retrievers` no longer exist.

**Fix** (around line 22-27):

```python
try:
    from langchain.docstore.document import Document
    from langchain.retrievers import EnsembleRetriever
except ImportError:
    from langchain_core.documents import Document
    from langchain_classic.retrievers import EnsembleRetriever
```

The old branch still works for LangChain 0.2.x.

### 3.3 `agent/retriever.py` — pin OpenAI embedding base URL

**Problem**: when `OPENAI_BASE_URL` is set globally for the LLM solver
(e.g. pointing to a DeepSeek proxy), `OpenAIEmbeddings()` would inherit it and
silently send embedding traffic to the wrong endpoint.

**Fix**: construct the embedding client with an explicit
`https://api.openai.com/v1` base URL (or with `OPENAI_EMBEDDING_BASE_URL`
when you really do want a different endpoint).

### 3.4 `agent/model.py` — multi-provider routing, tokenizer fallback, request timeout

Three additions:

1. **`openai_compatible` provider**: when `OPENAI_BASE_URL` is set and
   `MODEL_PROVIDER` is *not* `openai`, the LLM client is built with the proxy
   URL. This is what enables DeepSeek and LM Studio.
2. **Tokenizer fallback**: if `tiktoken.encoding_for_model(model_name)` raises
   `KeyError` (for non-GPT models), fall back to `cl100k_base`. Token-count
   estimates are off by a few %, but the final accuracy is unaffected.
3. **`LLM_REQUEST_TIMEOUT`** (default 90 s): every LLM call is wrapped in a
   per-request timeout. On timeout the call returns the literal string
   `[LLM_ERROR] timeout`, allowing the ReAct agent to hit `max_depth` and exit
   gracefully — instead of hanging the whole batch (a real incident
   encountered during the Qwen/ReadSchema run on a 56822×74 table).

### 3.5 `agent/model.py` — explicit `MODEL_PROVIDER=openai` override

**Use case**: you want to run a control experiment on the *official* OpenAI
endpoint while `OPENAI_BASE_URL` is still pointing to a third-party proxy in
your shell. Setting `MODEL_PROVIDER=openai` now hard-routes the LLM client to
the official OpenAI client and ignores `OPENAI_BASE_URL`. The OpenAI launcher
script `scripts/run_openai_experiments.sh` relies on this.

### 3.6 New conversion scripts

- `Bird_transform/scripts/bird_single_to_jsonl.py`
- `TabFact_transform/scripts/tabfact_to_jsonl.py`

---

## 4. Python environment

This fork uses **[uv](https://github.com/astral-sh/uv)** instead of conda for
dependency management. `vllm` is intentionally excluded — we only run the
agent through OpenAI-compatible APIs.

### 4.1 Create the venv

```bash
uv venv --python 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements-api.txt
```

### 4.2 `requirements-api.txt` vs. upstream `requirements.txt`

| Package | upstream `requirements.txt` | this fork's `requirements-api.txt` |
|---|---|---|
| vllm | yes | **no** (we only use APIs) |
| langchain-community | no | **yes** (needed by `retriever.py`) |
| transformers | no | **yes** (top-level import in `model.py`; we still skip torch in API mode) |

All other entries are unchanged from upstream (faiss-cpu, openai,
langchain-*, etc.).

### 4.3 API keys

```bash
export OPENAI_API_KEY="<your openai key>"      # text-embedding-3-large
# Optional, only when using the DeepSeek backend:
export DEEPSEEK_API_KEY="<your deepseek key>"
# Optional, only when using LM Studio for Qwen:
export LM_STUDIO_URL="http://<host>:<port>/v1"
export LM_STUDIO_MODEL="qwen/qwen3.6-27b"
```

`vllm_server.sh` is *not* used; `agent/model.py`'s vLLM branch only fires when
`MODEL_PROVIDER=vllm` is selected.

---

## 5. Recommended workflow

```bash
source .venv/bin/activate
export OPENAI_API_KEY="..."

# 1. Build retrieval indexes (once per dataset)
python build_db.py --dataset_path data/tabfact/test.jsonl              --max_encode_cell 1000
python build_db.py --dataset_path data/bird/minidev_single_full.jsonl  --max_encode_cell 1000

# 2. Run all 10 groups for one LLM
bash scripts/run_deepseek_experiments.sh   # or run_qwen_experiments.sh / run_openai_experiments.sh

# 3. Aggregate Table 2 and Table 3
python scripts/extract_bird_retrieval_gt.py
python scripts/eval_retrieval.py    --exp_tag repro
python scripts/aggregate_table2.py  --exp_tag repro --model_name deepseek-v4-flash

# 4. Render the consolidated report
python scripts/render_report.py
```

`db/{task}_{stem}/` is regenerated by `build_db.py`; `output/{tag}_{task}_{method}/`
is regenerated by `run.py`.

---

## 6. Change-log summary

| Type | Path | Note |
|---|---|---|
| add | `LOCAL_CHANGES.md` | this file |
| add | `requirements-api.txt` | API-only dependency list |
| add | `TabFact_transform/` | TabFact data + conversion + docs |
| add | `Bird_transform/` | BIRD Mini-Dev data + conversion + docs |
| add | `data/tabfact/*.jsonl` | converted artefacts consumed by `run.py` |
| add | `data/bird/*.jsonl` | converted artefacts consumed by `run.py` |
| add | `scripts/run_all_experiments.sh` | generic 5-method × 2-dataset launcher |
| add | `scripts/run_deepseek_experiments.sh` | DeepSeek-v4-flash wrapper |
| add | `scripts/run_qwen_experiments.sh` | Qwen / LM Studio wrapper |
| add | `scripts/run_openai_experiments.sh` | OpenAI gpt-3.5 wrapper |
| add | `scripts/list_lmstudio_models.py` | LM Studio model discovery |
| add | `scripts/extract_bird_retrieval_gt.py` | Bird retrieval GT (sqlglot-based) |
| add | `scripts/eval_retrieval.py` | Col / Cell R, P, F1 evaluator |
| add | `scripts/aggregate_table2.py` | Table 2 markdown builder |
| add | `scripts/render_report.py` | unified four-LLM reproduction report |
| modify | `utils/load_data.py` | fix `stop_at=-1` slicing |
| modify | `agent/retriever.py` | LangChain import compat + pinned embedding URL |
| modify | `agent/model.py` | new providers, tokenizer fallback, request timeout, MODEL_PROVIDER override |
| keep | `README.md` (renamed `README_ORIGINAL.md`), `run.py`, `build_db.py`, etc. | upstream behaviour preserved |
