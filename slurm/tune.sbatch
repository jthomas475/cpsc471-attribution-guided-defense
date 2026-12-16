#!/bin/bash
#SBATCH -J agd-tune
#SBATCH -p gpu_devel
#SBATCH --gpus=1
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -t 5:59:00
#SBATCH -o /nfs/roberts/scratch/cpsc4710/%u/logs/%x-%j.out
# Threshold-tuning set (held-out train steps) on the gpu_devel lane; writes its own shard so
# it can run alongside the education_gpu job. Resubmit to continue.
set -euo pipefail
source /nfs/roberts/project/cpsc4710/$USER/agd/slurm/env.sh
export HF_HUB_OFFLINE=1 AGD_SHARD=.tune
nvidia-smi --query-gpu=name,memory.total --format=csv
P="$PY scripts/run_pipeline.py --run $RUN"
$P --stages predict,attrib,cf --split train --limit ${N:-200}
echo TUNE DONE
