#!/bin/bash
#SBATCH -J agd-pilot
#SBATCH -p education_gpu
#SBATCH --gpus=1
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 23:59:00
#SBATCH -o /nfs/roberts/scratch/cpsc4710/%u/logs/%x-%j.out
# 200-step pilot on test_website (proposal: "a 200-sample, one-model pilot already answers
# both questions"). Every step is resumable; resubmitting continues where it stopped.
set -euo pipefail
source /nfs/roberts/project/cpsc4710/$USER/agd/slurm/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
P="$PY scripts/run_pipeline.py --run $RUN"
N=${N:-200}
ALLV=clean,attack,neutral,benign,attack_virus,attack_noinstr,attack_here,attack_S,attack_L
$P --stages hooks
# 3-sample end-to-end check first (same output files, so nothing is recomputed later)
$P --stages predict,attrib,cf,ig,faith --split test_website --limit 3 --ig-limit 2 --faith-limit 2
$P --stages predict --split test_website --limit $N --variants $ALLV
$P --stages predict --split test_website --limit $N --variants clean,attack,neutral,benign --prompts generic,specific
$P --stages attrib,cf --split test_website --limit $N
$P --stages ig --split test_website --limit $N --ig-limit 120
$P --stages faith --split test_website --limit $N --faith-limit 200
echo PILOT DONE
