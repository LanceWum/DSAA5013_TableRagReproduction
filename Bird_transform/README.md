# BIRD Mini-Dev → TableRAG-ready jsonl

This document explains how to download **BIRD Mini-Dev (MINIDEV)** and produce
the jsonl consumed by `data/bird/minidev_single_full.jsonl`.

> The TableRAG paper's BirdQA (308 rows) is private; we substitute it with the
> single-table subset of BIRD Mini-Dev (~86 rows).

---

## Directory layout (what you should have when done)

All BIRD-related files live inside this folder; do **not** put MINIDEV under
the project root's `external/` or anywhere else.

```
table_rag/
├── Bird_transform/                        # ← this directory
│   ├── README.md
│   ├── requirements.txt
│   ├── data/BIRD/MINIDEV/                 # raw MINIDEV (unzip here)
│   │   ├── mini_dev_sqlite.json
│   │   └── dev_databases/{db_id}/*.sqlite
│   ├── scripts/bird_single_to_jsonl.py
│   └── output/minidev_single_full.jsonl   # produced by the script
└── data/bird/minidev_single_full.jsonl    # copy here for run.py
```

---

## Step 1: download MINIDEV

### 1.1 Download URL

| Source | Link |
|---|---|
| Official OSS (recommended) | https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip |
| Google Drive | https://drive.google.com/file/d/13VLWIwpw5E3d5DUkMvzw7hvHE67a4XkG/view |
| GitHub | https://github.com/bird-bench/mini_dev |

After unzipping you should have `mini_dev_sqlite.json` and `dev_databases/`.
They may sit one level deeper (`mini_dev/` or `mini_dev_data/`) depending on
the archive — flatten as needed.

### 1.2 Place under `Bird_transform/data/BIRD/MINIDEV/`

```text
Bird_transform/data/BIRD/MINIDEV/mini_dev_sqlite.json
Bird_transform/data/BIRD/MINIDEV/dev_databases/{db_id}/{db_id}.sqlite
```

### 1.3 Sanity check

```bash
cd <PROJECT_ROOT>/Bird_transform

test -f data/BIRD/MINIDEV/mini_dev_sqlite.json && echo "json OK"
ls data/BIRD/MINIDEV/dev_databases | wc -l   # should be 11
```

You do **not** need: `dev_tables.json`, `mini_dev_*_gold.sql`, MySQL/PostgreSQL
JSON. The conversion script does not read them.

---

## Step 2: install conversion deps

```bash
cd <PROJECT_ROOT>/Bird_transform
pip install -r requirements.txt   # pandas, sqlglot, tqdm
```

For running TableRAG itself you also need the project's uv venv and
`OPENAI_API_KEY`; see `../LOCAL_CHANGES.md`.

---

## Step 3: build the jsonl

```bash
python scripts/bird_single_to_jsonl.py \
  --bird_dir data/BIRD/MINIDEV \
  --split mini_dev_sqlite \
  --output output/minidev_single_full.jsonl \
  --max_examples -1 \
  --max_rows 0
```

What the script does:

1. Read `mini_dev_sqlite.json` (500 rows).
2. Parse the gold SQL with **sqlglot** and keep only single-table queries.
3. Dump the referenced table from SQLite into `table_text` (`--max_rows 0`
   means *no truncation*).
4. Execute the gold SQL on the same SQLite to obtain the answer string `label`.
5. Emit a TableRAG `bird`-task jsonl line per sample.

Successful run prints:

```
Wrote 86 examples -> output/minidev_single_full.jsonl
Skipped 414 items: {'not_single_table': 414}
```

| Flag | Meaning |
|---|---|
| `--bird_dir` | should be `data/BIRD/MINIDEV` |
| `--split` | should be `mini_dev_sqlite` |
| `--max_rows 0` | dump every row (matches the gold SQL semantics) |
| `--max_examples -1` | no cap (yields ~86 rows after single-table filtering) |

The output file is ~1.5 GB because the largest tables (e.g. `cards`, 56822
rows) are materialised in full. This is expected.

### Per-row schema

```json
{
  "question": "natural-language question",
  "label": "42",
  "table_caption": "debit_card_specializing",
  "table_id": "debit_card_specializing-customers",
  "table_text": [["col1", "col2"], ["v1", "v2"]],
  "db_id": "debit_card_specializing",
  "SQL": "SELECT ...",
  "difficulty": "simple",
  "question_id": 0
}
```

`db_id` and `SQL` are kept for debugging and for building Table 3 GT;
`run.py` itself only uses `question`, `label`, `table_text`.

---

## Step 4: hook up to TableRAG

### 4.1 Copy the jsonl into `data/bird/`

The path must contain the substring `bird` so `run.py` selects the bird
adapter.

```bash
mkdir -p <PROJECT_ROOT>/data/bird
cp output/minidev_single_full.jsonl \
   <PROJECT_ROOT>/data/bird/minidev_single_full.jsonl
```

### 4.2 Build the retrieval index

```bash
cd <PROJECT_ROOT>
source .venv/bin/activate
export OPENAI_API_KEY="<your key>"

python build_db.py \
  --dataset_path data/bird/minidev_single_full.jsonl \
  --max_encode_cell 1000
```

Output dir: `db/bird_minidev_single_full/`. With 86 rows + giant tables this
is the most expensive step in the whole pipeline (OpenAI embedding cost).

### 4.3 Run

```bash
python run.py \
  --dataset_path data/bird/minidev_single_full.jsonl \
  --agent_type TableRAG \
  --model_name deepseek-v4-flash \
  --embed_model_name text-embedding-3-large \
  --max_encode_cell 1000 \
  --top_k 5 \
  --stop_at 3 \
  --verbose \
  --log_dir output/bird_minidev_tablerag
```

Set `--agent_type` to `PyReAct` / `ReadSchema` / `RandSampling` /
`TableSampling` to reproduce the other rows of Table 2.

---

## One-shot reference

```bash
# 0. Download minidev.zip and unzip it under Bird_transform/data/BIRD/MINIDEV/

# 1. Convert
cd <PROJECT_ROOT>/Bird_transform
pip install -r requirements.txt
python scripts/bird_single_to_jsonl.py \
  --bird_dir data/BIRD/MINIDEV \
  --split mini_dev_sqlite \
  --output output/minidev_single_full.jsonl \
  --max_examples -1 \
  --max_rows 0

# 2. Wire up
cp output/minidev_single_full.jsonl ../data/bird/minidev_single_full.jsonl
cd ..
source .venv/bin/activate
export OPENAI_API_KEY="<your key>"
python build_db.py --dataset_path data/bird/minidev_single_full.jsonl --max_encode_cell 1000
python run.py --dataset_path data/bird/minidev_single_full.jsonl --agent_type TableRAG \
  --max_encode_cell 1000 --stop_at 3 --verbose --log_dir output/bird_minidev_tablerag
```

---

## FAQ

**Why only 86 rows?**
MINIDEV has 500 SQLs, most of which are multi-table joins. We keep only the
86 single-table queries to match BirdQA's "single-table QA" semantics.

**Is `not_single_table=414` normal?**
Yes — about 414 rows are filtered.

**Can I diff against the paper's BirdQA per-row?**
No, the official package is unavailable; this is a faithful but not identical
substitute.

**Smoke test, faster?**
Use `--max_rows 500` and a different output filename (~13 MB), but for
proper evaluation keep `--max_rows 0` so the gold SQL's expected answer
matches the materialised table.

---

## References

- [BIRD Mini-Dev](https://github.com/bird-bench/mini_dev)
- [BIRD paper](https://arxiv.org/abs/2305.03111)
- Project-level notes: `../LOCAL_CHANGES.md`
