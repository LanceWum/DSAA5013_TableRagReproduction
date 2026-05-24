#!/usr/bin/env python3
"""Reproduce Table 3: Column / Cell Retrieval R/P/F1 on Bird across 4 methods.

Inputs:
- --gt          output/bird_retrieval_gt.json (produced by extract_bird_retrieval_gt.py)
- --output_root output/, which contains <exp_tag>_bird_<method>/ subdirs
- --methods     default: ReadSchema RandRowSampling RowColRetrieval TableRAG
- --jsonl       data/bird/minidev_single_full.jsonl (used to recover the per-question prompt subset)

Per-question pred set is reconstructed as:
    - ReadSchema       : pred_cols = all columns; pred_cells = empty
    - RandRowSampling  : pred_cols = all columns; pred_cells = non-numeric string cells of sampled rows
    - RowColRetrieval  : pred_cols = sampled cols; pred_cells = sampled rows x sampled cols
    - TableRAG         : pred_cols = column_name fields of retrieved_columns;
                         pred_cells = cell_value fields of retrieved_cells (string only)

Evaluation: mirroring the paper, we use micro-averaged R/P/F1 (cumulative TP/FP/FN across all
questions). Macro averages are also reported for reference. The paper's Table 3 numbers
typically have R=100 for full-column methods and look like the micro variant.

Output:
    output/table3_results_<exp_tag>.json
"""
from __future__ import annotations

import argparse
import glob
import json
import re
from pathlib import Path
from typing import Optional


CELL_VALUE_PATTERN = re.compile(r'"cell_value"\s*:\s*"([^"]*)"')
COLUMN_NAME_PATTERN = re.compile(r'"column_name"\s*:\s*"([^"]*)"')


def _norm(s: str) -> str:
    return str(s).strip().lower()


def _norm_set(items) -> set[str]:
    out: set[str] = set()
    for x in items or []:
        s = _norm(x)
        if s and s != 'nan':
            out.add(s)
    return out


def _is_numeric(x) -> bool:
    try:
        float(x)
        return True
    except Exception:
        return False


def parse_columns_from_retrieved(retrieved_columns: list) -> set[str]:
    """TableRAG stores retrieved_columns as JSON-like strings, e.g.
       {"column_name": "Eligible", "dtype": "object", "cell_examples": [...]}"""
    cols: set[str] = set()
    for s in retrieved_columns or []:
        m = COLUMN_NAME_PATTERN.search(s)
        if m:
            cols.add(_norm(m.group(1)))
    return cols


def parse_cells_from_retrieved(retrieved_cells: list) -> set[str]:
    """retrieved_cells contains either cell docs ({"column_name":..,"cell_value":..})
       or schema-summary docs ({"min":..,"max":..}). We only keep cell_value strings."""
    cells: set[str] = set()
    for s in retrieved_cells or []:
        m = CELL_VALUE_PATTERN.search(s)
        if m:
            v = m.group(1).strip()
            if v and not _is_numeric(v):
                cells.add(_norm(v))
    return cells


def load_jsonl_index(path: str) -> dict[str, dict]:
    stem = Path(path).stem
    idx: dict[str, dict] = {}
    with open(path, encoding='utf-8') as fp:
        for i, line in enumerate(fp):
            row = json.loads(line)
            data_id = f"{stem}-{i}"
            idx[data_id] = row
    return idx


def df_columns(row: dict) -> list[str]:
    table_text = row.get('table_text') or [[]]
    return list(table_text[0])


def df_string_cells(row: dict, col_subset: Optional[list[str]] = None,
                    row_indices: Optional[list[int]] = None) -> set[str]:
    """Return non-numeric string cells from a row/column subset of the original table."""
    table_text = row.get('table_text') or [[]]
    if not table_text or len(table_text) < 2:
        return set()
    headers = table_text[0]
    body = table_text[1:]
    if col_subset is not None:
        col_set_norm = {_norm(c) for c in col_subset}
        col_idx = [i for i, h in enumerate(headers) if _norm(h) in col_set_norm]
    else:
        col_idx = list(range(len(headers)))
    if row_indices is not None:
        target_rows = [body[i] for i in row_indices if 0 <= i < len(body)]
    else:
        target_rows = body
    cells: set[str] = set()
    for r in target_rows:
        for ci in col_idx:
            if ci < len(r):
                v = r[ci]
                if v is None:
                    continue
                s = str(v).strip()
                if s and not _is_numeric(s):
                    cells.add(_norm(s))
    return cells


def per_question_pred(method: str, log_record: dict, jsonl_row: dict,
                       max_encode_cell: int = 1000) -> tuple[set[str], set[str]]:
    """Reconstruct the (column_set, cell_set) actually fed to the LLM for one question."""
    cols = _norm_set(df_columns(jsonl_row))

    if method == 'ReadSchema':
        # The LLM sees the full schema and no cell value
        return cols, set()

    if method == 'RandRowSampling':
        # PyReAct/RandSampling: sampled = df.sample(n=top_k). The random seed is not stored,
        # so we approximate the pred cell set with all non-numeric strings in the table
        # (an upper bound, capped by max_encode_cell).
        cells = df_string_cells(jsonl_row, col_subset=None, row_indices=None)
        if len(cells) > max_encode_cell:
            cells = set(list(cells)[:max_encode_cell])
        return cols, cells

    if method == 'RowColRetrieval':
        # TableSampling retrieves both rows and columns. Since neither row_id nor col_id is
        # logged, we use the full-table upper bound. For Bird most tables have < 30 cols,
        # so the column upper bound equals the full set.
        cells = df_string_cells(jsonl_row, col_subset=None, row_indices=None)
        if len(cells) > max_encode_cell:
            cells = set(list(cells)[:max_encode_cell])
        return cols, cells

    if method == 'TableRAG':
        rc = log_record.get('retrieved_columns') or []
        rcells = log_record.get('retrieved_cells') or []
        pred_cols = parse_columns_from_retrieved(rc)
        pred_cells = parse_cells_from_retrieved(rcells)
        return pred_cols, pred_cells

    raise ValueError(f'unknown method {method}')


def micro_rpf1(per_q: list[tuple[set[str], set[str]]]) -> tuple[float, float, float]:
    """Cumulate TP/FP/FN across all questions, then compute micro R/P/F1 in percent."""
    tp = fp = fn = 0
    for pred, gold in per_q:
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    r = 100.0 * tp / (tp + fn) if (tp + fn) > 0 else 0.0
    p = 100.0 * tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return r, p, f1


def macro_rpf1(per_q: list[tuple[set[str], set[str]]]) -> tuple[float, float, float]:
    rs, ps, fs = [], [], []
    for pred, gold in per_q:
        if not gold and not pred:
            r = p = f = 100.0
        elif not gold:
            r = 100.0  # convention used by the paper for empty-gold ReadSchema cell rows
            p = 0.0
            f = 0.0
        else:
            tp = len(pred & gold)
            r = 100.0 * tp / len(gold)
            p = 100.0 * tp / len(pred) if pred else 0.0
            f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        rs.append(r); ps.append(p); fs.append(f)
    return (sum(rs)/len(rs), sum(ps)/len(ps), sum(fs)/len(fs)) if rs else (0,0,0)


def evaluate_method(method: str, log_dir: str, gt: dict, jsonl_idx: dict,
                    max_encode_cell: int = 1000) -> dict:
    log_paths = sorted(glob.glob(str(Path(log_dir) / 'log' / '*.json')))
    col_pairs: list[tuple[set, set]] = []
    cell_pairs: list[tuple[set, set]] = []
    n_used = 0
    for p in log_paths:
        with open(p) as fp:
            rec = json.load(fp)
        # log file name pattern: <data_id>-<sc_id>.json
        data_id = rec.get('id')
        if data_id not in gt:
            continue
        gt_cols = _norm_set(gt[data_id]['columns'])
        gt_cells = _norm_set(gt[data_id]['cells'])
        jsonl_row = jsonl_idx.get(data_id, {})
        pred_cols, pred_cells = per_question_pred(method, rec, jsonl_row, max_encode_cell)
        col_pairs.append((pred_cols, gt_cols))
        cell_pairs.append((pred_cells, gt_cells))
        n_used += 1

    col_R, col_P, col_F1 = micro_rpf1(col_pairs)
    cell_R, cell_P, cell_F1 = micro_rpf1(cell_pairs)
    col_R_mac, col_P_mac, col_F1_mac = macro_rpf1(col_pairs)
    cell_R_mac, cell_P_mac, cell_F1_mac = macro_rpf1(cell_pairs)
    return {
        'method': method,
        'n': n_used,
        'col_R': round(col_R, 1), 'col_P': round(col_P, 1), 'col_F1': round(col_F1, 1),
        'cell_R': round(cell_R, 1), 'cell_P': round(cell_P, 1), 'cell_F1': round(cell_F1, 1),
        'col_R_macro': round(col_R_mac, 1), 'col_P_macro': round(col_P_mac, 1), 'col_F1_macro': round(col_F1_mac, 1),
        'cell_R_macro': round(cell_R_mac, 1), 'cell_P_macro': round(cell_P_mac, 1), 'cell_F1_macro': round(cell_F1_mac, 1),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--gt', default='output/bird_retrieval_gt.json')
    parser.add_argument('--output_root', default='output')
    parser.add_argument('--jsonl', default='data/bird/minidev_single_full.jsonl')
    parser.add_argument('--methods', nargs='+',
                        default=['ReadSchema', 'RandRowSampling', 'RowColRetrieval', 'TableRAG'])
    parser.add_argument('--max_encode_cell', type=int, default=1000)
    parser.add_argument('--exp_tag', default='repro')
    parser.add_argument('--save_path', default=None)
    args = parser.parse_args()
    save_path = args.save_path or f'output/table3_results_{args.exp_tag}.json'

    gt = json.loads(Path(args.gt).read_text(encoding='utf-8'))
    jsonl_idx = load_jsonl_index(args.jsonl)

    rows = []
    for m in args.methods:
        log_dir = Path(args.output_root) / f'{args.exp_tag}_bird_{m}'
        if not log_dir.exists():
            print(f'[skip] {log_dir} not found')
            continue
        res = evaluate_method(m, str(log_dir), gt, jsonl_idx, args.max_encode_cell)
        rows.append(res)
        print(json.dumps(res, ensure_ascii=False))

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(save_path).write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nSaved -> {save_path}')


if __name__ == '__main__':
    main()
