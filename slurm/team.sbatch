#!/bin/bash
#SBATCH -J agd-team
#SBATCH -c 6
#SBATCH --mem=64G
#SBATCH -o agd-team-%j.out
# Worker job for teammates' Bouchet accounts. Uses Tyler's code, environment, model and
# prepared samples (read-only) and writes results to /nfs/roberts/scratch/cpsc4710/$USER/agd_out.
# Partition, GPUs and time limit go on the sbatch command line; the slice via --export:
#
#   sbatch -p education_gpu --gpus=1 -t 23:59:00 \
#     --export=ALL,SPLIT=test_website,OFFSET=200,LIMIT=280 \
#     /nfs/roberts/project/cpsc4710/cpsc4710_tzc2/agd/slurm/team.sbatch
#
# With --gpus=2 the slice is split in half, one worker per GPU. Resubmitting the same
# command resumes where the previous job stopped.
set -euo pipefail
umask 022
: "${SPLIT:?set SPLIT}" "${OFFSET:?set OFFSET}" "${LIMIT:?set LIMIT}"
export AGD_ROOT=/nfs/roberts/project/cpsc4710/cpsc4710_tzc2/agd
export AGD_SCRATCH=/nfs/roberts/scratch/cpsc4710/cpsc4710_tzc2
export RUN=$AGD_SCRATCH/results/main
export AGD_OUT=/nfs/roberts/scratch/cpsc4710/$USER/agd_out
mkdir -p "$AGD_OUT" && chmod g+rx "$AGD_OUT"
exec > >(tee -a "$AGD_OUT/job-$SLURM_JOB_ID.log") 2>&1
source "$AGD_ROOT/slurm/env.sh"
export HF_HUB_OFFLINE=1
echo "worker $USER split=$SPLIT offset=$OFFSET limit=$LIMIT out=$AGD_OUT"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
# Preflight: fail fast (with a readable message) if anything shared is not accessible.
test -r "$RUN/hooks.json" && test -x "$PY" && test -d "$HF_HOME/hub" || { echo "PREFLIGHT FAILED"; exit 2; }
$PY -c "import agd, torch; assert torch.cuda.is_available(); print('preflight ok', torch.cuda.device_count(), 'GPU(s)')"

ALLV=clean,attack,neutral,benign,attack_virus,attack_noinstr,attack_here,attack_S,attack_L
work() {  # gpu offset limit
  local tag="${USER#cpsc4710_}.${SLURM_JOB_ID}.g$1"
  local P="$PY scripts/run_pipeline.py --run $RUN --split $SPLIT --offset $2 --limit $3"
  export CUDA_VISIBLE_DEVICES=$1 AGD_SHARD=".$tag"
  $P --stages predict --variants $ALLV
  $P --stages predict --variants clean,attack,neutral,benign --prompts generic,specific
  $P --stages attrib,cf
  echo "WORKER g$1 DONE"
}
NG=$(nvidia-smi -L | wc -l)
if [ "$NG" -ge 2 ]; then
  H=$(( LIMIT / 2 ))
  work 0 "$OFFSET" "$H" > "$AGD_OUT/job-$SLURM_JOB_ID.g0.log" 2>&1 & P0=$!
  work 1 $(( OFFSET + H )) $(( LIMIT - H )) > "$AGD_OUT/job-$SLURM_JOB_ID.g1.log" 2>&1 & P1=$!
  wait $P0 $P1  # (a bare `wait` would also wait for the log tee and never return)
else
  work 0 "$OFFSET" "$LIMIT"
fi
echo TEAM JOB DONE
