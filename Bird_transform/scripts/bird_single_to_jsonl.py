#!/usr/bin/env python3
"""Convert BIRD (single-table SQL subset) to TableRAG bird-task jsonl."""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd
import sqlglot
from sqlglot import exp
from tqdm import tqdm

SPLIT_FILES = {
    "dev": "dev.json",
    "train": "train.json",
    "test": "test.json",
    "mini_dev_sqlite": "mini_dev_sqlite.json",
    "mini_dev_mysql": "mini_dev_mysql.json",
    "mini_dev_postgresql": "mini_dev_postgresql.json",
}


def get_sqlite_path(bird_dir: Path, db_id: str) -> Path | None:
    candidates = [
        bird_dir / "data" / "dev_databases" / db_id / f"{db_id}.sqlite",
        bird_dir / "dev_databases" / db_id / f"{db_id}.sqlite",
        bird_dir / "data" / "dev_databases" / db_id / "sqlite" / f"{db_id}.sqlite",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def extract_table_names(sql: str) -> set[str] | None:
    try:
        parsed = sqlglot.parse_one(sql, read="sqlite")
    except Exception:
        return None
    tables: set[str] = set()
    for node in parsed.walk():
        if isinstance(node, exp.Table) and node.name:
            tables.add(node.name.lower())
    return tables


def sql_result_to_label(rows: list) -> str:
    if not rows:
        return ""
    parts: list[str] = []
    for row in rows:
        if isinstance(row, (list, tuple)):
            for v in row:
                if v is not None:
                    parts.append(str(v))
        else:
            if row is not None:
                parts.append(str(row))
    return ", ".join(parts)


def dataframe_to_table_text(df: pd.DataFrame) -> list[list[str]]:
    df = df.astype(str)
    return [df.columns.tolist()] + df.values.tolist()


def resolve_table_name(conn: sqlite3.Connection, table_name: str) -> str | None:
    cursor = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    )
    names = [row[0] for row in cursor.fetchall()]
    lower_map = {n.lower(): n for n in names}
    return lower_map.get(table_name.lower())


def load_table(conn: sqlite3.Connection, table_name: str, max_rows: int) -> pd.DataFrame:
    real_name = resolve_table_name(conn, table_name)
    if real_name is None:
        raise ValueError(f"table not found: {table_name}")
    quoted = real_name.replace('"', '""')
    query = f'SELECT * FROM "{quoted}"'
    if max_rows > 0:
        query += f" LIMIT {int(max_rows)}"
    return pd.read_sql_query(query, conn)


def convert_bird(
    bird_dir: str,
    output: str,
    split: str = "dev",
    max_examples: int = -1,
    max_rows: int = 0,
):
    """
    Build TableRAG jsonl from BIRD single-table examples.

    Args:
        bird_dir: Root of BIRD package (contains data/dev.json and dev_databases/)
        output: Output jsonl path (use a path containing 'bird' for run.py)
        split: dev, train, or test
        max_examples: Stop after N written examples (-1 = no limit)
        max_rows: Cap rows per table (0 = full table; use 500 for smoke tests)
    """
    bird_root = Path(bird_dir).resolve()
    split_file = SPLIT_FILES.get(split)
    if not split_file:
        raise ValueError(f"split must be one of {list(SPLIT_FILES)}")

    json_path = bird_root / "data" / split_file
    if not json_path.is_file():
        json_path = bird_root / split_file
    if not json_path.is_file():
        raise FileNotFoundError(
            f"Cannot find {split_file} under {bird_root}/data/ or {bird_root}/"
        )

    records = json.load(open(json_path, encoding="utf-8"))
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    n_skip = 0
    skip_reasons: dict[str, int] = {}

    def bump(reason: str):
        nonlocal n_skip
        n_skip += 1
        skip_reasons[reason] = skip_reasons.get(reason, 0) + 1

    with open(out_path, "w", encoding="utf-8") as out_fp:
        for item in tqdm(records, desc=f"bird-{split}"):
            sql = item.get("SQL") or item.get("sql")
            question = item.get("question", "")
            db_id = item.get("db_id", "")
            if not sql or not db_id:
                bump("missing_sql_or_db")
                continue

            tables = extract_table_names(sql)
            if tables is None:
                bump("sql_parse_error")
                continue
            if len(tables) != 1:
                bump("not_single_table")
                continue
            table_name = next(iter(tables))

            sqlite_path = get_sqlite_path(bird_root, db_id)
            if sqlite_path is None:
                bump("sqlite_not_found")
                continue

            try:
                conn = sqlite3.connect(sqlite_path)
                df = load_table(conn, table_name, max_rows)
                if df.empty:
                    bump("empty_table")
                    conn.close()
                    continue
                table_text = dataframe_to_table_text(df)

                cursor = conn.cursor()
                cursor.execute(sql)
                label = sql_result_to_label(cursor.fetchall())
                conn.close()
            except Exception:
                bump("sqlite_error")
                continue

            if not label.strip():
                bump("empty_label")
                continue

            table_id = f"{db_id}-{table_name}".replace(" ", "_")
            record = {
                "question": question,
                "label": label,
                "table_caption": db_id,
                "table_id": table_id,
                "table_text": table_text,
                "db_id": db_id,
                "SQL": sql,
                "difficulty": item.get("difficulty"),
                "question_id": item.get("question_id"),
            }
            out_fp.write(json.dumps(record, ensure_ascii=False) + "\n")
            n_written += 1
            if max_examples > 0 and n_written >= max_examples:
                break

    print(f"Wrote {n_written} examples -> {out_path}")
    if n_skip:
        print(f"Skipped {n_skip} items: {skip_reasons}")


def main():
    parser = argparse.ArgumentParser(description="BIRD single-table -> TableRAG jsonl")
    parser.add_argument(
        "--bird_dir",
        default="data/BIRD",
        help="BIRD root (default: Bird_transform/data/BIRD)",
    )
    parser.add_argument(
        "--output",
        default="output/minidev_single.jsonl",
        help="Output jsonl (default: Bird_transform/output/dev_single.jsonl)",
    )
    parser.add_argument(
        "--split",
        default="mini_dev_sqlite",
        choices=list(SPLIT_FILES),
        help="Use mini_dev_sqlite for Bird_transform/data/BIRD/MINIDEV",
    )
    parser.add_argument("--max_examples", type=int, default=50)
    parser.add_argument("--max_rows", type=int, default=500)
    args = parser.parse_args()

    script_dir = Path(__file__).resolve().parent
    bird_transform_root = script_dir.parent
    bird_dir = Path(args.bird_dir)
    if not bird_dir.is_absolute():
        bird_dir = bird_transform_root / bird_dir
    output = Path(args.output)
    if not output.is_absolute():
        output = bird_transform_root / output

    convert_bird(
        str(bird_dir),
        str(output),
        split=args.split,
        max_examples=args.max_examples,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
