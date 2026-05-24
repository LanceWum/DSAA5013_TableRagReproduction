#!/usr/bin/env python3
"""Convert official TabFact (Table-Fact-Checking repo) to TableRAG jsonl."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from tqdm import tqdm

SPLIT_TO_EXAMPLES = {
    "test": "tokenized_data/test_examples.json",
    "val": "tokenized_data/val_examples.json",
    "train": "tokenized_data/train_examples.json",
}


def _find_csv(tables_dir: Path, table_id: str) -> Path | None:
    for sub in ("all_csv", ""):
        path = tables_dir / sub / table_id if sub else tables_dir / table_id
        if path.is_file():
            return path
    return None


def csv_to_table_text(csv_path: Path) -> list[list[str]]:
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as fp:
        sample = fp.read(4096)
    delimiter = "#" if sample.count("#") >= sample.count(",") else ","
    with open(csv_path, newline="", encoding="utf-8", errors="replace") as fp:
        rows = [
            [cell.strip() for cell in row]
            for row in csv.reader(fp, delimiter=delimiter)
            if any(cell.strip() for cell in row)
        ]
    if not rows:
        raise ValueError(f"empty table: {csv_path}")
    return rows


def convert_tabfact(
    tabfact_dir: str,
    output: str,
    split: str = "test",
    max_examples: int = -1,
    tables_subdir: str = "data",
):
    """
    Build TableRAG jsonl from a cloned Table-Fact-Checking repository.

    Args:
        tabfact_dir: Path to cloned https://github.com/wenhuchen/Table-Fact-Checking
        output: Output jsonl path (path should contain 'tabfact' for run.py)
        split: train, val, or test
        max_examples: Max statements to export (-1 = all in split)
        tables_subdir: Subdirectory under tabfact_dir that holds CSV tables (default: data)
    """
    root = Path(tabfact_dir).resolve()
    if split not in SPLIT_TO_EXAMPLES:
        raise ValueError(f"split must be one of {list(SPLIT_TO_EXAMPLES)}")

    examples_path = root / SPLIT_TO_EXAMPLES[split]
    tables_dir = root / tables_subdir
    if not examples_path.is_file():
        raise FileNotFoundError(
            f"Missing {examples_path}. Clone TabFact into data/Table-Fact-Checking:\n"
            "  git clone https://github.com/wenhuchen/Table-Fact-Checking.git"
        )
    if not tables_dir.is_dir():
        raise FileNotFoundError(f"Missing tables dir: {tables_dir}")

    with open(examples_path, encoding="utf-8") as fp:
        examples = json.load(fp)

    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    table_cache: dict[str, list[list[str]]] = {}
    n_written = 0
    n_skip = 0

    with open(out_path, "w", encoding="utf-8") as out_fp:
        for table_id, payload in tqdm(examples.items(), desc=f"tabfact-{split}"):
            statements, labels, caption = payload[0], payload[1], payload[2]
            if table_id not in table_cache:
                csv_path = _find_csv(tables_dir, table_id)
                if csv_path is None:
                    n_skip += len(statements)
                    continue
                try:
                    table_cache[table_id] = csv_to_table_text(csv_path)
                except ValueError:
                    n_skip += len(statements)
                    continue

            table_text = table_cache[table_id]
            table_caption = caption if isinstance(caption, str) else str(caption)
            table_key = table_id.removesuffix(".csv")

            for statement, label in zip(statements, labels):
                record = {
                    "statement": statement,
                    "label": int(label),
                    "table_caption": table_caption,
                    "table_id": table_key,
                    "table_text": table_text,
                }
                out_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                n_written += 1
                if max_examples > 0 and n_written >= max_examples:
                    break
            if max_examples > 0 and n_written >= max_examples:
                break

    print(f"Wrote {n_written} examples -> {out_path}")
    if n_skip:
        print(f"Skipped {n_skip} statements (missing or empty CSV)")


def main():
    parser = argparse.ArgumentParser(description="TabFact -> TableRAG jsonl")
    parser.add_argument(
        "--tabfact_dir",
        default="data/Table-Fact-Checking",
        help="Cloned Table-Fact-Checking root (default: TabFact_transform/data/Table-Fact-Checking)",
    )
    parser.add_argument(
        "--output",
        default="output/test.jsonl",
        help="Output jsonl (default: TabFact_transform/output/test.jsonl)",
    )
    parser.add_argument(
        "--split",
        default="test",
        choices=list(SPLIT_TO_EXAMPLES),
        help="Official split: test (recommended), val, or train",
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=-1,
        help="Max statements (-1 = full split)",
    )
    parser.add_argument(
        "--tables_subdir",
        default="data",
        help="Subdir under tabfact_dir containing all_csv/",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    transform_root = script_dir.parent
    tabfact_dir = Path(args.tabfact_dir)
    if not tabfact_dir.is_absolute():
        tabfact_dir = transform_root / tabfact_dir
    output = Path(args.output)
    if not output.is_absolute():
        output = transform_root / output

    convert_tabfact(
        str(tabfact_dir),
        str(output),
        split=args.split,
        max_examples=args.max_examples,
        tables_subdir=args.tables_subdir,
    )


if __name__ == "__main__":
    main()
