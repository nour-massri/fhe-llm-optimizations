#!/bin/bash
#SBATCH -J spec-cache
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=320G
#SBATCH -t 4:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/cache-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/cache-%j.err
# e2e_plan.sbatch's gpu stage split at the twin (planned_round_cached): MODE=save records the rounds on the CPU twin
# once and pickles the record (PKL); MODE=load builds the model, restores PKL and compiles / sets up / runs the
# rounds on the device, skipping the twin's prompt + record. Same runtime, plans and calibration as the gpu stage.
#   sbatch -p mit_normal,mit_preemptable --mem=200G --export=ALL,MODE=save spec_perseus/round_cache.sbatch
#   sbatch -G rtx_pro_6000:1 --export=ALL,MODE=load spec_perseus/round_cache.sbatch
# (save peaks well under the gpu stage's 151 GB; load is the gpu stage minus the twin's prompt + record)
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
MODE=${MODE:?MODE=save or MODE=load}
WIN=${WIN:-mbpp_235}
ROUNDS=${ROUNDS:-2}
TAG=${TAG:-${WIN}_r${ROUNDS}}
APLAN=${APLAN:-bootstrap_placements/llama_tfhe_argmax_vrt}
OUT=$R/round/$TAG
GR=$P/graphs/e2e_$TAG
NAME=e2e_$TAG
PKL=${PKL:-$OUT/twin_record.pkl}
SNAP=$HF_HOME/hub/models--z-lab--LLaMA3.1-8B-Instruct-DFlash-UltraChat/snapshots/d3af30def9601abdd10810aba220d692f0e803f0
DCFG=${DCFG:-$S/dflash-accept/results_fhe/configs_llama_cheb.json}
RT="$(sed -n 's/^runtime=//p' "$APLAN/PLAN_CMD.txt")"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export PF_SELECT_SIGN=${PF_SELECT_SIGN:-$(sed -n 's/^sign=//p' "$APLAN/PLAN_CMD.txt")}
ARGS=(--window "$W/$WIN.npz" --model "$MODEL" --configs "$CFG_VERIFY" --drafter "$SNAP" --drafter-configs "$DCFG"
      --rounds "$ROUNDS" --vplan "bootstrap_placements/${NAME}_v" --aplan "bootstrap_placements/${NAME}_a"
      --stages "$GR/stages.json")
echo "[job] $(hostname) mode=$MODE win=$WIN rounds=$ROUNDS pkl=$PKL gpu=$(gpu_info) restart=${SLURM_RESTART_COUNT:-0}"
t0=$(date +%s)
case $MODE in
save)
    env $RT PF_PCMM_CALIB_IN="$OUT/pcmm_calib.json" $PY -m perseus.examples.llama.planned_round_cached "${ARGS[@]}" \
        --save "$PKL" ;;
load)
    module load cuda/13.1.0
    env $RT PF_PCMM_CALIB_IN="$OUT/pcmm_calib.json" $PY -m perseus.examples.llama.planned_round_cached "${ARGS[@]}" \
        --load "$PKL" --repeat "${REPEAT:-2}" --work-dir "${WORK:-$OUT/work_cache_${SLURM_JOB_ID:-local}}" \
        --out "$OUT/gpu_${SLURM_JOB_ID:-local}.json" ;;
*) echo "unknown MODE $MODE" >&2; exit 2 ;;
esac
echo "[job] mode $MODE done in $(( $(date +%s) - t0 ))s"
