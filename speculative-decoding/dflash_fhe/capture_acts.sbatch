#!/bin/bash
#SBATCH -J dflash-acts
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o dflash-acts-%j.out
#SBATCH -e dflash-acts-%j.err
# Submit from the repo root. Reuses the dflash-accept venv and HF snapshots (offline).
set -euo pipefail
WORK=${WORK:-/orcd/scratch/orcd/011/iwk/dflash-accept}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME=${HF_HOME:-/orcd/scratch/orcd/011/iwk/hf} HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
source "$WORK/.venv/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python speculative-decoding/dflash_fhe/capture_acts.py --out "$WORK/results_fhe/acts_c129.npz" "$@"
