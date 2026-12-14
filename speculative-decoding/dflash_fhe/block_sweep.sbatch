#!/bin/bash
#SBATCH -J dflash-block-sweep
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o dflash-block-sweep-%j.out
#SBATCH -e dflash-block-sweep-%j.err
# Submit from the repo root. Reuses the dflash-accept venv (dflash[local] datasets) and HF snapshots.
set -euo pipefail
WORK=${WORK:-/orcd/scratch/orcd/011/iwk/dflash-accept}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
export HF_HOME=${HF_HOME:-/orcd/scratch/orcd/011/iwk/hf} HF_HUB_OFFLINE=1
source "$WORK/.venv/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python speculative-decoding/dflash_fhe/block_sweep.py --out "$WORK/results/block_sweep.json" "$@"
