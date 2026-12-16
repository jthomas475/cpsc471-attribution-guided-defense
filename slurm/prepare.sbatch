#!/bin/bash
#SBATCH -J agd-prepare
#SBATCH -p education
#SBATCH -c 6
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o /nfs/roberts/scratch/cpsc4710/%u/logs/%x-%j.out
# Download Multimodal-Mind2Web (resumes partial downloads), then crop the sample sets.
set -euo pipefail
source "$(dirname "$0")/env.sh" 2>/dev/null || source /nfs/roberts/project/cpsc4710/$USER/agd/slurm/env.sh
$PY -c "
from huggingface_hub import snapshot_download
import os
snapshot_download('osunlp/Multimodal-Mind2Web', repo_type='dataset', local_dir=os.environ['AGD_M2W_DIR'], max_workers=4)
print('dataset ready', flush=True)"
mkdir -p "$RUN"
# Test sets: all of test_website, ~1/4 of test_domain (distribution-shift ablation).
# Threshold tuning: a held-out slice of train (never used for reported numbers).
$PY scripts/prepare.py --split test_website --frac 1.0 --out "$RUN" &
$PY scripts/prepare.py --split test_domain --frac 0.25 --out "$RUN" &
$PY scripts/prepare.py --split train --frac 0.06 --out "$RUN" &
wait
wc -l "$RUN"/samples_*.jsonl
