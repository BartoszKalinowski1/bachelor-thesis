#!/bin/bash -l
# Build (or update) the project's environment on Rysy inside the container. Submit on Rysy from
# the project directory:   mkdir -p logs && sbatch rysy_build_env.slurm
# It runs as a job because the login node kills `uv sync` and has no apptainer. No GPU is used.
#SBATCH -J PROJECT-env
#SBATCH -A g107-3014            # the project's rysy-gpu Slurm account
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH -c 4
#SBATCH --mem=24G
#SBATCH --gres=cpuonly:4        # CPU-only cores: charges CPU-hours, not GPU-hours
#SBATCH --qos=normal
#SBATCH -t 01:00:00
#SBATCH -o logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
SIF="$HOME/containers/debian12.sif"
if [ ! -f "$SIF" ]; then mkdir -p "$(dirname "$SIF")"; apptainer pull "$SIF" docker://debian:12-slim; fi
apptainer exec -B /lu/tetyda -B /etc/pki "$SIF" bash -c '
  set -euo pipefail
  export PATH=$HOME/.local/bin:$PATH UV_PYTHON_PREFERENCE=only-managed
  uv sync --locked
  # debian:12-slim has no CA certificates: use the host bundle (bound with -B /etc/pki).
  export SSL_CERT_FILE=/etc/pki/tls/certs/ca-bundle.crt REQUESTS_CA_BUNDLE=/etc/pki/tls/certs/ca-bundle.crt
  [ -f "$HOME/.tabpfn_token" ] && export TABPFN_TOKEN=$(cat "$HOME/.tabpfn_token")
  .venv/bin/python -c "import torch; print(\"torch\", torch.__version__, \"cuda build\", torch.version.cuda)"
  # Download shared data and model weights once, here, so that array tasks never download in parallel.
  if [ -f units.txt ]; then .venv/bin/python worker.py --units-file units.txt --prefetch-only; fi
  echo "venv files: $(find .venv | wc -l)"
'
