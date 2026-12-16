#!/bin/bash
#SBATCH -J agd-gpu
#SBATCH -p education_gpu
#SBATCH --gpus=1
#SBATCH --constraint="gpu:a40|gpu:rtx_5000_ada"
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 23:59:00
#SBATCH -o /nfs/roberts/scratch/cpsc4710/%u/logs/%x-%j.out
# Usage: sbatch slurm/gpu.sbatch <run_pipeline.py args...>
# e.g.   sbatch slurm/gpu.sbatch --stages hooks,predict,attrib --split test_website --limit 200
set -euo pipefail
source /nfs/roberts/project/cpsc4710/$USER/agd/slurm/env.sh
export HF_HUB_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
$PY scripts/run_pipeline.py --run "$RUN" "$@"
