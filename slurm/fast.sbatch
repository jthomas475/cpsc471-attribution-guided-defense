#!/bin/bash
#SBATCH -J agd-fast
#SBATCH -p gpu_devel
#SBATCH --gpus=1
#SBATCH --constraint="gpu:h200|gpu:b200|gpu:rtx_pro_6000_blackwell"
#SBATCH -c 6
#SBATCH --mem=96G
#SBATCH -t 5:59:00
#SBATCH -o /nfs/roberts/scratch/cpsc4710/%u/logs/%x-%j.out
# Fast-lane follow-ups: IG convergence check, IG on ~200 clicks, online defense. Resumable.
set -euo pipefail
source /nfs/roberts/project/cpsc4710/$USER/agd/slurm/env.sh
export HF_HUB_OFFLINE=1 AGD_SHARD=.fast
nvidia-smi --query-gpu=name,memory.total --format=csv
bash slurm/link_workers.sh
[ -s "$RUN/ig_convergence.jsonl" ] || $PY scripts/ig_convergence.py --run "$RUN" --n 4 --out "$RUN/ig_convergence.jsonl"
P="$PY scripts/run_pipeline.py --run $RUN"
# Online defense on fully attributed slices (round 1 reuses predict+attrib; only fired steps cost).
$P --stages defense --split test_domain --limit 300
$P --stages defense --split test_website --offset 760 --limit 213
# IG on a sample of clicks, for occlusion-IG agreement (IG does not converge for this model;
# see ig_convergence.jsonl), then deletion curves.
$P --stages ig --split test_domain --ig-variants attack,clean --ig-limit 100
$P --stages faith --split test_domain --faith-limit 150
echo FAST DONE
