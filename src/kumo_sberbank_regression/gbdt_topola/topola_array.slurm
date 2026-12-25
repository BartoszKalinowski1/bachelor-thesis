#!/bin/bash -l
#SBATCH -J gbdt-sberbank
#SBATCH -A g107-3015
#SBATCH -p topola
#SBATCH --qos=hpc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem=8G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%A_%a.out
set -euo pipefail
UNITS="${1:?usage: sbatch --array=0-14%15 topola_array.slurm units-gbdt.txt}"
cd "$SLURM_SUBMIT_DIR"
K=$((SLURM_ARRAY_TASK_MAX + 1))
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
LIMIT_MIN=$(squeue -h -j "${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}" -o %l | head -1 | awk -F'[-:]' '{ if (NF==4) m=$1*1440+$2*60+$3; else if (NF==3) m=$1*60+$2; else m=$1; print m }')
MARGIN_MIN=15
BUDGET_MIN=$(( LIMIT_MIN > 2 * MARGIN_MIN ? LIMIT_MIN - MARGIN_MIN : LIMIT_MIN / 2 ))
.venv/bin/python worker_gbdt.py --units-file "$UNITS" --shard "$SLURM_ARRAY_TASK_ID/$K" --budget-minutes "$BUDGET_MIN" --log "logs/units-$SLURM_ARRAY_TASK_ID.jsonl"
