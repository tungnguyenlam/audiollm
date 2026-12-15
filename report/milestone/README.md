# COMP5020 Milestone Report

The main file is `main.tex` and the bibliography is `references.bib`. The template files `icml2026.sty`, `icml2026.bst`, `fancyhdr.sty`, `algorithm.sty` and `algorithmic.sty` are unchanged copies from the course template, used in preprint mode as in the proposal. The limit is 6 pages excluding references, and the current build has 6 pages plus references.

## Build

```sh
latexmk -pdf main.tex     # or: pdflatex main; bibtex main; pdflatex main; pdflatex main
```

## Sources of the numbers

- All WERs and paired bootstrap intervals come from `results/master_results.jsonl` and the per-utterance files written by `scripts/eval_and_bootstrap.py`.
- The cross-schedule comparisons use the same `paired_bootstrap_wer` (2,000 speaker resamples, seed 2026); they are saved in `results/analysis/milestone_cross_schedule_bootstrap.json`.
- `fig_delta.pdf` is regenerated from the per-utterance files by `.venv/bin/python report/milestone/make_fig_delta.py <results_dir>`.
- The efficiency numbers come from `results/efficiency/` (see `report/compression/efficiency.tex`).

## Before submission

- Fill in the mentor line, and have each member confirm the contribution paragraph.
- Submit the PDF together with a zip of this directory.
