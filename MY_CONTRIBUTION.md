# My Contribution — TableRAG Reproducibility Study

**Author**: Xiaoyang Wu (50047797)
**Affiliation**: Hong Kong University of Science and Technology (Guangzhou)
**Course**: DSAA5013, Spring 2026
**Repository**: <https://github.com/LanceWum/DSAA5013_TableRagReproduction>

---

## Project at a glance

A four-LLM controlled-variable reproduction study of *TableRAG: Million-Token
Table Understanding with Language Models* (NeurIPS 2024). Five methods × two
datasets × three solver LLMs = **30 experiment groups, ~5,600 ReAct sessions**,
plus the paper's GPT-3.5 baseline as the fourth reference column.

| Solver LLM | Architecture | Endpoint |
|---|---|---|
| `gpt-3.5-turbo-0125` | dense | OpenAI official (same model as the paper) |
| `deepseek-v4-flash`  | 284B-A13B MoE | DeepSeek API |
| `qwen/qwen3.6-27b`   | 27B dense     | LM Studio (LAN) |

---

## My contributions

1. **Multi-LLM experimental infrastructure.**
   Designed the `EXP_TAG`-based output isolation in
   `scripts/run_all_experiments.sh` so the same upstream codebase serves three
   different LLM backends without log collisions. Built three launcher
   wrappers (`run_deepseek_experiments.sh`, `run_qwen_experiments.sh`,
   `run_openai_experiments.sh`) and the LM Studio bridge
   (`scripts/list_lmstudio_models.py`). Added a `MODEL_PROVIDER=openai`
   override in `agent/model.py` so the OpenAI control run is never hijacked
   when a third-party `OPENAI_BASE_URL` is still in the shell.

2. **Robustness patch — `LLM_REQUEST_TIMEOUT`.**
   Diagnosed an experiment-hanging incident on Qwen + ReadSchema (LM Studio
   socket-hang on a 56,822 × 74 `cards` table at sample 60). Added a
   per-request timeout in `agent/model.py` that returns `[LLM_ERROR] timeout`
   on timeout, allowing the ReAct agent to exit at `max_depth` instead of
   hanging the whole batch. Combined with `--load_exist=True`, this enables
   loss-less resumption from any failed sample.

3. **Three-LLM controlled-variable study.**
   Ran 30 experiment groups (5 methods × 2 datasets × 3 LLMs) totalling
   ~5,600 ReAct sessions. Produced `output/{repro,qwen,openai}_*` and the
   three `table3_results_*.json` files shipped in the repository.

4. **Table 3 ground-truth pipeline.**
   Wrote `scripts/extract_bird_retrieval_gt.py` (sqlglot-based SQL parser to
   recover GT columns and string literals) and `scripts/eval_retrieval.py`
   (Col / Cell R, P, F1 evaluator with both micro and macro averages).
   Neither GT nor evaluator for Table 3 retrieval metrics is shipped by
   upstream.

5. **TMLR-formatted reproducibility report.**
   Authored the consolidated reproduction report (`report/report.tex`,
   ~6-8 pages, single-author, TMLR `[preprint]` style) including:
   - the closed-form decomposition of the residual gap into Retrieval-Recall
     × Solver × Eval-strictness factors,
   - the `sc=10 → sc=1` binomial analysis,
   - the ReAct-ability-factor mapping that explains every Qwen vs. DeepSeek
     difference (and the one Qwen-wins-on Cell-F1 case),
   - the dataset-feature deep dive that quantifies why our Mini-Dev /
     TabFact[:100] numbers cannot match the paper's BirdQA / synthetic
     TabFact in absolute terms, and exactly how much each factor contributes.

   Also produced the markdown source-of-truth `REPRODUCTION_REPORT.md`
   (10 sections, fully data-driven by `scripts/render_report.py`).

---

## Headline reproduction result

| Method | Paper GPT-3.5 (sc=10) | OpenAI (sc=1) | DeepSeek 284B-A13B | Qwen 27B |
|---|---:|---:|---:|---:|
| ReadTable        | 9.1 | 14.0 | 20.9 | 14.0 |
| ReadSchema       | 40.3 | 27.9 | 46.5 | 43.0 |
| RandRowSampling  | 34.7 | 26.7 | 45.3 | 40.7 |
| RowColRetrieval  | 39.6 | 32.6 | 43.0 | 33.7 |
| **TableRAG**     | **45.5** | **32.6** | **46.5** | **40.7** |
| TableRAG − ReadTable | **+36.4** | **+18.6** | **+25.6** | **+26.7** |

All four LLMs reproduce the qualitative TableRAG advantage; the absolute-number
offset is shown to be **dataset-driven, not LLM-driven**.

---

## Repository

- **GitHub**: <https://github.com/LanceWum/DSAA5013_TableRagReproduction>
- **TMLR-style report (LaTeX)**: `report/report.tex` (Overleaf-ready,
  see `report/README.md` for compile instructions)
- **Markdown report**: `REPRODUCTION_REPORT.md` (auto-generated from
  `output/*/result.json` by `scripts/render_report.py`)
- **Code-change summary**: `LOCAL_CHANGES.md`
- **API / tokenizer / provider routing notes**: `REPRODUCE_GUIDE.md`
