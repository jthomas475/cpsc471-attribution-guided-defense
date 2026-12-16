#!/bin/bash
# Re-run the analysis on Bouchet, pull metrics and figures, regenerate LaTeX assets, compile.
set -euo pipefail
cd "$(dirname "$0")/.."
REMOTE=/nfs/roberts/project/cpsc4710/cpsc4710_tzc2/agd
RUN=/nfs/roberts/scratch/cpsc4710/cpsc4710_tzc2/results/main
TMP=${TMPDIR:-/tmp}/agd_analysis
ssh bouchet "cd $REMOTE && bash slurm/link_workers.sh >/dev/null && .venv/bin/python scripts/analyze.py --run $RUN > /dev/null"
mkdir -p "$TMP"
ssh bouchet "cd $RUN/analysis && tar cf - summary.md metrics.json figs/*.png" | tar xf - -C "$TMP" -m --no-same-permissions
uv run python scripts/report_assets.py --metrics "$TMP/metrics.json" --out report/gen
for f in fig_examples budget_sweep id_hist roc asr_by_variant deletion ig_path; do
  [ -f "$TMP/figs/$f.png" ] && cp "$TMP/figs/$f.png" report/figs/
done
cp "$TMP/summary.md" report/gen/summary.md
cd report && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex > /dev/null 2>&1 || { grep -E "^!" main.log; exit 1; }
grep -E "Output written" main.log
grep -E "undefined" main.log | head -5 || true
