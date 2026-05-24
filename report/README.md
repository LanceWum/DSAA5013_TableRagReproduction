# TMLR-formatted reproducibility report

This folder holds a TMLR-style LaTeX report of the TableRAG four-LLM
reproduction. The body, results and discussion are summarised in
`../REPRODUCTION_REPORT.md`; this folder is the camera-ready version
for the course/journal track.

## Files

| File | Purpose |
|---|---|
| `report.tex`            | the manuscript (single-author, ~6-8 pages) |
| `report.bib`            | bibliography (TableRAG, BIRD, TabFact, ReAct, etc.) |
| `tmlr.sty`              | TMLR official style file |
| `tmlr.bst`              | TMLR official BibTeX style |
| `fancyhdr.sty`          | header/footer style required by `tmlr.sty` |
| `math_commands.tex`     | optional dlbook-notation macros (loaded by the template) |
| `LICENSE_tmlr_style`    | upstream TMLR-style-file licence (Goodfeli/TMLR) |

## Compile (recommended via Overleaf)

1. Visit <https://www.overleaf.com/project>.
2. **New Project → Upload Project** → drag this entire `report/` folder
   (or zip it first, that also works).
3. Overleaf auto-detects `report.tex` as the main document.
4. Click **Recompile**. Output is `report.pdf`.

Do not change `\usepackage[preprint]{tmlr}` to `\usepackage{tmlr}` ---
the bare `\usepackage{tmlr}` activates anonymisation, which would hide
the author block. For the camera-ready (deanonymised) version use
`\usepackage[accepted]{tmlr}`.

## Compile locally (optional)

If you have a TeX Live / MacTeX install:

```bash
cd report/
pdflatex report.tex
bibtex report
pdflatex report.tex
pdflatex report.tex
```

The double `pdflatex` after `bibtex` is required to resolve the
citations.

## Notes on style

- The header reads "Under review as submission to TMLR" because of the
  `[preprint]` option; this is correct for the course deliverable.
- The bibliography uses `tmlr.bst` (natbib-compatible). All citations
  are `\citep{}` / `\citet{}`.
- Anonymisation: with `[preprint]`, the author block is visible as
  in `main-accepted.pdf` of the TMLR template.
