# TabFact → TableRAG-ready jsonl

This document explains how to fetch the official **TabFact** corpus and
produce `data/tabfact/test.jsonl` for `run.py`.

> TabFact is the default task of TableRAG: Yes/No fact verification over a
> table (`statement` + `label` 0/1).

---

## Directory layout (what you should have when done)

All TabFact-related files live inside this folder.

```
table_rag/
├── TabFact_transform/                     # ← this directory
│   ├── README.md
│   ├── requirements.txt
│   ├── data/Table-Fact-Checking/          # cloned official repo
│   │   ├── tokenized_data/
│   │   │   └── test_examples.json         # required: split + labels
│   │   └── data/all_csv/                  # required: ~16573 wiki tables
│   │       └── *.csv
│   ├── scripts/tabfact_to_jsonl.py
│   └── output/test.jsonl                  # produced
└── data/tabfact/test.jsonl                # copy target for run.py
```

---

## Step 1: clone the TabFact repo

### 1.1 Clone

```bash
cd <PROJECT_ROOT>/TabFact_transform
git clone https://github.com/wenhuchen/Table-Fact-Checking.git data/Table-Fact-Checking
cd data/Table-Fact-Checking
```

### 1.2 Pull the CSV tables (Git LFS — important!)

The Wikipedia tables under `data/all_csv/` are stored in Git LFS. If the
directory is empty or only contains pointer files, run:

```bash
# inside data/Table-Fact-Checking
git lfs install
git lfs pull
```

If `git-lfs` is not installed yet, install it first (Ubuntu example):

```bash
sudo apt-get install git-lfs
```

### 1.3 Sanity check

```bash
cd <PROJECT_ROOT>/TabFact_transform

test -f data/Table-Fact-Checking/tokenized_data/test_examples.json && echo "annotations OK"
ls data/Table-Fact-Checking/data/all_csv | wc -l   # should be ~16573
```

| Path | Required | Purpose |
|---|---|---|
| `tokenized_data/test_examples.json` | yes | test-split statements + labels |
| `data/all_csv/*.csv` | yes | the actual table content |
| `tokenized_data/train_examples.json` | optional | only for converting train |
| `tokenized_data/val_examples.json` | optional | only for converting val |
| `preprocessed_data_program/` | no | LPA-only assets, unused by TableRAG |

References: <https://tabfact.github.io/> · repo:
<https://github.com/wenhuchen/Table-Fact-Checking>

---

## Step 2: install conversion deps

```bash
cd <PROJECT_ROOT>/TabFact_transform
pip install -r requirements.txt   # tqdm only
```

For running TableRAG itself, see `../LOCAL_CHANGES.md`.

---

## Step 3: build the jsonl

### 3.1 Full test split (recommended)

```bash
python scripts/tabfact_to_jsonl.py \
  --tabfact_dir data/Table-Fact-Checking \
  --split test \
  --output output/test.jsonl \
  --max_examples -1
```

This emits ~12779 statements (matching the official test size).

### 3.2 Truncated export (rarely needed)

`--max_examples 100` writes only the first N. For real evaluation use the
full file and let `run.py --stop_at` choose how many to evaluate.

### 3.3 What the script does

1. Read `tokenized_data/{split}_examples.json` (each table → multiple
   `(statement, label, caption)` triples).
2. For each `table_id`, locate the `.csv` under `data/all_csv/` and convert
   it to `table_text` (header row first).
3. Emit a TableRAG `tabfact`-task jsonl line per statement.

| Flag | Meaning |
|---|---|
| `--tabfact_dir` | usually `data/Table-Fact-Checking` |
| `--split` | `test` (also accepts `val`, `train`) |
| `--max_examples` | -1 = full split; positive integer truncates |
| `--output` | output path; convention is to keep the split name in it |

### 3.4 Per-row schema

```json
{
  "statement": "the only tournament that tony lema win in be the open championship",
  "label": 1,
  "table_caption": "tony lema",
  "table_id": "2-1570274-4.html",
  "table_text": [["tournament", "wins", "..."], ["masters tournament", "0", "..."]]
}
```

- `label`: 1 = supports (entailed), 0 = refutes; the model is expected to
  reply Yes/No.
- The natural-language field is `statement`, *not* `question`.

---

## Step 4: hook up to TableRAG

### 4.1 Copy into `data/tabfact/`

The path must contain the substring `tabfact`, otherwise `run.py` /
`build_db.py` cannot pick the right task adapter.

```bash
mkdir -p <PROJECT_ROOT>/data/tabfact
cp <PROJECT_ROOT>/TabFact_transform/output/test.jsonl \
   <PROJECT_ROOT>/data/tabfact/test.jsonl
```

### 4.2 Build the retrieval index

```bash
cd <PROJECT_ROOT>
source .venv/bin/activate
export OPENAI_API_KEY="<your key>"

python build_db.py --dataset_path data/tabfact/test.jsonl --max_encode_cell 1000
```

Output dir: `db/tabfact_test/`. The full test set is large; build the index
once and reuse it.

### 4.3 Run

```bash
python run.py \
  --dataset_path data/tabfact/test.jsonl \
  --agent_type TableRAG \
  --max_encode_cell 1000 \
  --stop_at 3 \
  --verbose \
  --log_dir output/tabfact_test_tablerag
```

Set `--agent_type` to `PyReAct` (= ReadTable) for the baseline.

---

## One-shot reference

```bash
# 0. Clone + LFS (one-time)
cd <PROJECT_ROOT>/TabFact_transform
git clone https://github.com/wenhuchen/Table-Fact-Checking.git data/Table-Fact-Checking
cd data/Table-Fact-Checking && git lfs pull && cd ../..

# 1. Convert
pip install -r requirements.txt
python scripts/tabfact_to_jsonl.py \
  --tabfact_dir data/Table-Fact-Checking \
  --split test \
  --output output/test.jsonl \
  --max_examples -1

# 2. Wire up
cp output/test.jsonl ../data/tabfact/test.jsonl
cd ..
source .venv/bin/activate
export OPENAI_API_KEY="<your key>"
python build_db.py --dataset_path data/tabfact/test.jsonl --max_encode_cell 1000
python run.py --dataset_path data/tabfact/test.jsonl --agent_type TableRAG \
  --max_encode_cell 1000 --stop_at 3 --verbose --log_dir output/tabfact_test_tablerag
```

---

## FAQ

**`all_csv/` is empty or many "skip" lines during conversion?**
You forgot `git lfs pull`. Re-run step 1.2.

**How do I convert val/train?**
`--split val` or `--split train` and rename `--output`. The TableRAG paper
evaluates on `test`.

---

## References

- [TabFact website](https://tabfact.github.io/)
- [Table-Fact-Checking repo](https://github.com/wenhuchen/Table-Fact-Checking)
- Project-level notes: `../LOCAL_CHANGES.md`
