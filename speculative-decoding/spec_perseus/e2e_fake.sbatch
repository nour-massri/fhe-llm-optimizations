#!/bin/bash
#SBATCH -J spec-e2e
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=320G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/e2e-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/e2e-%j.err
# The whole non-interactive speculative round on the CPU twin (numpy fake, no GPU): prompt pass, then ROUNDS rounds
# of drafter -> draft heads + TFHE argmax -> embed -> verify -> target heads + argmax -> encrypted acceptance ->
# commit; the client's decrypted tokens against the window's plaintext greedy continuation. Runs under a verify
# plan's runtime line and PCMM calibration (VPLAN).
#   sbatch --export=ALL,WIN=mbpp_235,ROUNDS=2 spec_perseus/e2e_fake.sbatch
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
WIN=${WIN:-mbpp_235}
ROUNDS=${ROUNDS:-2}
VPLAN=${VPLAN:-bootstrap_placements/spec_mbpp_235_inst}
OUT=$R/e2e/$WIN
mkdir -p "$OUT"
SNAP=$HF_HOME/hub/models--z-lab--LLaMA3.1-8B-Instruct-DFlash-UltraChat/snapshots/d3af30def9601abdd10810aba220d692f0e803f0
DCFG=${DCFG:-$S/dflash-accept/results_fhe/configs_llama_cheb.json}
RT_PLAN="$(sed -n 's/^runtime=//p' "$VPLAN/PLAN_CMD.txt")"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export PF_SELECT_SIGN=${PF_SELECT_SIGN:-hybrid:6000:0.5}
# the twin's PCMM is exact whatever the shift: record every linear's max |y| (the capture's PF_PCMM_CALIB_IN)
export PF_PCMM_CALIB=${PF_PCMM_CALIB:-$OUT/pcmm_calib_${SLURM_JOB_ID:-local}.json}
echo "[job] $(hostname) win=$WIN rounds=$ROUNDS vplan=$VPLAN drafter=$SNAP dcfg=$DCFG"
env $RT_PLAN $PY -m perseus.examples.llama.spec_e2e --window "$W/$WIN.npz" --model "$MODEL" --configs "$CFG_VERIFY" \
    --plan "$VPLAN" --drafter "$SNAP" --drafter-configs "$DCFG" --rounds "$ROUNDS" "$@" \
    --out "$OUT/e2e_fake_${SLURM_JOB_ID:-local}.json"
