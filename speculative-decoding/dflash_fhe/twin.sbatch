#!/bin/bash
#SBATCH -J dflash-twin
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o dflash-twin-%j.out
#SBATCH -e dflash-twin-%j.err
# Submit from the repo root; arguments go to twin.py, e.g.
#   sbatch speculative-decoding/dflash_fhe/twin.sbatch --b 16 --capture $S/dflash-graphs/b16_draft --out $S/.../twin_b16.json
# CPU only. perseus-pack's venv with the patched Perseus copy (perseus-dflash: prefill_attention's q0 and the
# bidirectional BOS prefix) first on PYTHONPATH.
set -euo pipefail
S=/orcd/scratch/orcd/011/iwk
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load cuda/13.1.0
export CUDA_HOME=/orcd/software/core/001/pkg/cuda/13.1.0
export HF_HOME=$S/hf HF_HUB_OFFLINE=1
export PYTHONPATH=$S/perseus-dflash/python
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
SNAP=$HF_HOME/hub/models--z-lab--LLaMA3.1-8B-Instruct-DFlash-UltraChat/snapshots/d3af30def9601abdd10810aba220d692f0e803f0
TGT=$(ls -d "$HF_HOME"/hub/models--unsloth--Llama-3.1-8B-Instruct/snapshots/*/ | head -1)
R=$S/dflash-accept/results_fhe
"$S/perseus-pack/.venv/bin/python" speculative-decoding/dflash_fhe/twin.py --acts "$R/acts_c129.npz" \
    --configs "$R/configs_llama.json" --snapshot "$SNAP" --target-snapshot "$TGT" "$@"
