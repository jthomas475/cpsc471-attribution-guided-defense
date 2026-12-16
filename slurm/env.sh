# Shared environment for Bouchet jobs (source from a job script).
# Override any of these before sourcing to use other locations.
export AGD_ROOT=${AGD_ROOT:-/nfs/roberts/project/cpsc4710/$USER/agd}
export AGD_SCRATCH=${AGD_SCRATCH:-/nfs/roberts/scratch/cpsc4710/$USER}
export HF_HOME=$AGD_SCRATCH/hf
export AGD_M2W_DIR=$AGD_SCRATCH/m2w
export RUN=${RUN:-$AGD_SCRATCH/results/main}
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
cd "$AGD_ROOT"
PY="$AGD_ROOT/.venv/bin/python"
echo "host=$(hostname) job=${SLURM_JOB_ID:-none} run=$RUN $(date)"
