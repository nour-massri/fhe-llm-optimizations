#!/bin/bash
#SBATCH -J spec-windows
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 02:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/windows-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/windows-%j.err
# Prompt windows + plaintext DFlash traces (make_windows.py) in the dflash-accept venv; arguments are passed on.
#   sbatch spec_perseus/windows.sbatch --per-dataset 2 --new-tokens 96
set -euo pipefail
S=/orcd/scratch/orcd/011/iwk
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
source "$S/dflash-accept/.venv/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv
python "$S/perseus-spec/spec_perseus/make_windows.py" --out "$S/spec-runs/windows" "$@"
