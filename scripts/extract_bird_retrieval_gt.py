#!/usr/bin/env python3
"""Extract retrieval ground truth from the `SQL` field of the Bird jsonl file.

For each sample we collect:
- gt_columns: every column referenced in the SQL (lower-cased)
- gt_cells:   every string literal in the SQL (numeric literals are dropped, mirroring
              the cell-retrieval semantics of Table 3 in the TableRAG paper)

Output JSON shape:
    { <data_id>: {"columns": [...], "cells": [...], "table_id": ..., "question": ...} }

`data_id` follows the convention used by utils.load_data.load_dataset: `<stem>-<i>`.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import sqlglot
from sqlglot import exp


def _walk_columns_and_literals(parsed) -> tuple[set[str], set[str]]:
    cols: set[str] = set()
    cells: set[str] = set()
    for node in parsed.walk():
        if isinstance(node, exp.Column) and node.name:
            cols.add(node.name.lower())
        elif isinstance(node, exp.Literal):
            # is_string=True means an 'xxx' literal; numeric literals are skipped.
            if node.is_string:
                v = node.this
                if v is not None and str(v).strip():
                    cells.add(str(v))
    return cols, cells


def extract_gt(jsonl_path: str, output_path: str) -> dict:
    in_path = Path(jsonl_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    stem = in_path.stem
    result: dict[str, dict] = {}
    n_total = 0
    n_parse_fail = 0

    with in_path.open(encoding='utf-8') as fp:
        for i, line in enumerate(fp):
            n_total += 1
            row = json.loads(line)
            sql = row.get('SQL') or row.get('sql') or ''
            data_id = f"{stem}-{i}"
            cols: set[str] = set()
            cells: set[str] = set()
            if sql:
                try:
                    parsed = sqlglot.parse_one(sql, read='sqlite')
                    cols, cells = _walk_columns_and_literals(parsed)
                except Exception:
                    n_parse_fail += 1
                    # Fallback: regex over single-quoted literals.
                    for m in re.finditer(r"'([^']*)'", sql):
                        s = m.group(1).strip()
                        if s:
                            cells.add(s)

            result[data_id] = {
                'table_id': row.get('table_id'),
                'question': row.get('question', ''),
                'sql': sql,
                'columns': sorted(cols),
                'cells': sorted(cells),
            }

    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f"[extract_bird_retrieval_gt] {n_total} rows -> {out_path}  (parse_fail={n_parse_fail})")
    return result


def main():
    parser = argparse.ArgumentParser(description='Extract retrieval ground truth from Bird jsonl SQL field.')
    parser.add_argument('--input', default='data/bird/minidev_single_full.jsonl')
    parser.add_argument('--output', default='output/bird_retrieval_gt.json')
    args = parser.parse_args()
    extract_gt(args.input, args.output)


if __name__ == '__main__':
    main()
