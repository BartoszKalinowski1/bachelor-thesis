#!/bin/bash -l
# One array task = one GPU = one shard of the units file. Submit on Rysy from the project directory:
#   mkdir -p logs results && sbatch --array=0-3%4 rysy_gpu_array.slurm units.txt
# K (here 4) = highest array index + 1 = number of shards. Always submit the whole range 0-(K-1).
# Rysy is small and shared: 2-4 GPUs at once by default (the QOS allows at most 2 nodes per user).
#SBATCH -J PROJECT
#SBATCH -A g107-3014            # the project's rysy-gpu Slurm account
#SBATCH -N 1
#SBATCH --ntasks-per-node=1     # always, with -c
#SBATCH -c 4
#SBATCH --mem=32G               # default is 6 GB per core
#SBATCH --gres=gpu:volta:1      # plain gpu:1 may give a 12 GB TITAN X
#SBATCH --constraint=volta32G   # V100 with 32 GB; drop it if 16 GB is enough (more nodes qualify)
#SBATCH --qos=normal            # at most 2 days
#SBATCH -t 04:00:00             # default is 6 h
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
UNITS="${1:?usage: sbatch --array=0-(K-1)%M rysy_gpu_array.slurm UNITS_FILE}"
cd "$SLURM_SUBMIT_DIR"
K=$((SLURM_ARRAY_TASK_MAX + 1))
LIMIT_MIN=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" -o %l | head -1 | awk -F'[-:]' '{ if (NF==4) m=$1*1440+$2*60+$3; else if (NF==3) m=$1*60+$2; else m=$1; print m }')
MARGIN_MIN=15                   # longer than the longest unit
BUDGET_MIN=$(( LIMIT_MIN > 2 * MARGIN_MIN ? LIMIT_MIN - MARGIN_MIN : LIMIT_MIN / 2 ))
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
# The token file is written by the user (chmod 600). Never print it or copy it into a log.
[ -f "$HOME/.tabpfn_token" ] && export TABPFN_TOKEN=$(cat "$HOME/.tabpfn_token")
export HF_HUB_OFFLINE=1         # weights were downloaded by rysy_build_env.slurm; tasks must not download
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# --nv passes the GPU into the container; the venv was built by rysy_build_env.slurm.
apptainer exec --nv -B /lu/tetyda "$HOME/containers/debian12.sif" \
    .venv/bin/python worker.py --units-file "$UNITS" --shard "$SLURM_ARRAY_TASK_ID/$K" \
    --budget-minutes "$BUDGET_MIN" --log "logs/units-$SLURM_ARRAY_TASK_ID.jsonl"
