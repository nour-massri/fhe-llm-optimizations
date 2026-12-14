#!/bin/bash
#SBATCH -J dprobe
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=160G
#SBATCH -t 2:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/dprobe-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/dprobe-%j.err
# The drafter alone on the CPU twin against the plaintext drafter's captured round (drafter_probe.py): minutes.
#   sbatch spec_perseus/drafter_probe.sbatch [--head]
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
VPLAN=${VPLAN:-bootstrap_placements/spec_mbpp_235_inst}
APLAN=${APLAN:-bootstrap_placements/llama_tfhe_argmax_vrt}
ACTS=${ACTS:-$S/dflash-accept/results_fhe/acts_c129.npz}
SNAP=$HF_HOME/hub/models--z-lab--LLaMA3.1-8B-Instruct-DFlash-UltraChat/snapshots/d3af30def9601abdd10810aba220d692f0e803f0
DCFG=${DCFG:-$S/dflash-accept/results_fhe/configs_llama_cheb.json}
RT="$(sed -n 's/^runtime=//p' "$APLAN/PLAN_CMD.txt")"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export PF_SELECT_SIGN=${PF_SELECT_SIGN:-$(sed -n 's/^sign=//p' "$APLAN/PLAN_CMD.txt")}
mkdir -p "$R/probe"
# the drafter's / heads' PCMM linears: e2e_plan's calibration (the twin's PCMM is exact whatever the shift)
CAL=${CAL:-$R/round/mbpp_235_r2/pcmm_calib.json}
env $RT PF_PCMM_CALIB_IN="$CAL" $PY -m perseus.examples.llama.drafter_probe --acts "$ACTS" --model "$MODEL" --configs "$CFG_VERIFY" \
    --drafter "$SNAP" --drafter-configs "$DCFG" --plan "$VPLAN" "$@" --out "$R/probe/dprobe_${SLURM_JOB_ID:-local}.json"
