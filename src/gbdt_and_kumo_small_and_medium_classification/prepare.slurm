#!/bin/bash -l
# Selekcja cech na Topoli (raz):  mkdir -p logs && sbatch prepare.slurm
#SBATCH -J prepare
#SBATCH -A g107-3015
#SBATCH -p topola
#SBATCH --qos=hpc
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem=17G
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export SLURM_CPUS_PER_TASK OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
.venv/bin/python prepare.py
