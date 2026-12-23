#!/bin/bash -l
# One array task = one shard of the units file. Submit from the project directory on ICM:
#   mkdir -p logs results && sbatch --array=0-15%16 topola_array.slurm units.txt
# K (here 16) = highest array index + 1 = number of shards. Always submit the whole range 0-(K-1).
# Keep K <= 128 and K x cpus <= 520.
#SBATCH -J PROJECT
#SBATCH -A g107-3015            # the project's Slurm account
#SBATCH -p topola
#SBATCH --qos=hpc
#SBATCH -N 1
#SBATCH -n 1                    # always: without it Slurm may give (and bill) more cores than -c
#SBATCH -c 4
#SBATCH --mem=8G                # at most about 2.2G per core fits a node evenly
#SBATCH -t 04:00:00             # default is only 30 min; maximum 7 days
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
UNITS="${1:?usage: sbatch --array=0-(K-1)%M topola_array.slurm UNITS_FILE}"
cd "$SLURM_SUBMIT_DIR"
K=$((SLURM_ARRAY_TASK_MAX + 1))
# One thread pool per task, sized to what Slurm gave. Without this numpy/LightGBM see all 28 cores.
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
# Budget = time limit minus a margin of one unit, so the worker stops itself before Slurm kills it.
LIMIT_MIN=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" -o %l | head -1 | awk -F'[-:]' '{ if (NF==4) m=$1*1440+$2*60+$3; else if (NF==3) m=$1*60+$2; else m=$1; print m }')
MARGIN_MIN=15                   # longer than the longest unit
BUDGET_MIN=$(( LIMIT_MIN > 2 * MARGIN_MIN ? LIMIT_MIN - MARGIN_MIN : LIMIT_MIN / 2 ))
# The venv was built on the login node with `uv sync --locked`; jobs only use it, they never sync.
.venv/bin/python worker.py --units-file "$UNITS" --shard "$SLURM_ARRAY_TASK_ID/$K" \
    --budget-minutes "$BUDGET_MIN" --log "logs/units-$SLURM_ARRAY_TASK_ID.jsonl"
