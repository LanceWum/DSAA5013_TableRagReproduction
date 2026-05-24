#!/usr/bin/env python3
"""Walk output/<exp_tag>_<task>_<method>/result.json and emit a Table 2 markdown summary.

Only the two reproduced datasets (Bird / TabFact) are kept; ArcadeQA is omitted.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

METHODS_PAPER_ORDER = [
    'ReadTable', 'ReadSchema', 'RandRowSampling', 'RowColRetrieval', 'TableRAG'
]
TASKS = ['bird', 'tabfact']

# Paper Table 2 GPT-3.5 column, used as a side-by-side reference
PAPER_GPT35 = {
    ('ReadTable',       'bird'):    9.1,
    ('ReadTable',       'tabfact'): None,
    ('ReadSchema',      'bird'):    40.3,
    ('ReadSchema',      'tabfact'): None,
    ('RandRowSampling', 'bird'):    34.7,
    ('RandRowSampling', 'tabfact'): None,
    ('RowColRetrieval', 'bird'):    39.6,
    ('RowColRetrieval', 'tabfact'): None,
    ('TableRAG',        'bird'):    45.5,
    ('TableRAG',        'tabfact'): None,
}


def load_acc(output_root: str, exp_tag: str = 'repro') -> dict:
    res = {}
    for method in METHODS_PAPER_ORDER:
        for task in TASKS:
            p = Path(output_root) / f'{exp_tag}_{task}_{method}' / 'result.json'
            if p.exists():
                d = json.loads(p.read_text(encoding='utf-8'))
                res[(method, task)] = d.get('accuracy')
            else:
                res[(method, task)] = None
    return res


def fmt_pct(v):
    if v is None:
        return 'N/A'
    return f'{v*100:.1f}' if v <= 1 else f'{v:.1f}'


def render_md(acc: dict, model_name: str) -> str:
    lines = []
    lines.append(f'### Table 2 reproduction (LLM = `{model_name}`, sc=1)')
    lines.append('')
    lines.append('| Method | BirdQA (paper / GPT-3.5, sc=10) | BirdQA (this run) | TabFact (paper) | TabFact (this run) |')
    lines.append('|---|---:|---:|---:|---:|')
    for m in METHODS_PAPER_ORDER:
        bird_paper = PAPER_GPT35[(m, 'bird')]
        bird_repro = acc.get((m, 'bird'))
        tabfact_paper = PAPER_GPT35[(m, 'tabfact')]
        tabfact_repro = acc.get((m, 'tabfact'))
        bp = f'{bird_paper:.1f}' if bird_paper is not None else 'N/A'
        br = fmt_pct(bird_repro)
        tp = f'{tabfact_paper:.1f}' if tabfact_paper is not None else '—'
        tr = fmt_pct(tabfact_repro)
        lines.append(f'| {m} | {bp} | {br} | {tp} | {tr} |')
    lines.append('')
    lines.append('Note: the paper does not report TabFact in Table 2; that column is included only for cross-LLM comparison within this work.')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_root', default='output')
    parser.add_argument('--model_name', default='unknown')
    parser.add_argument('--exp_tag', default='repro')
    parser.add_argument('--save_path', default=None)
    args = parser.parse_args()
    save_path = args.save_path or f'output/table2_markdown_{args.exp_tag}.md'
    acc = load_acc(args.output_root, args.exp_tag)
    md = render_md(acc, args.model_name)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    Path(save_path).write_text(md, encoding='utf-8')
    print(md)
    print(f'\nSaved -> {save_path}')


if __name__ == '__main__':
    main()
