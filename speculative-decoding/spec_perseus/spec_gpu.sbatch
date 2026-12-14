#!/bin/bash
#SBATCH -J spec-gpu
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -G rtx_pro_6000:1
#SBATCH -c 16
#SBATCH --mem=256G
#SBATCH -t 06:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/gpu-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/gpu-%j.err
# One verify round PLANNED on the GPU (spec_fake.sbatch's plan): the twin replays the prompt and the earlier rounds on
# the CPU, then the round's 32 block programs run on the device, each timed alone (REPEAT forwards, median).
#   sbatch --export=ALL,WIN=gsm8k_588,CAP_ROUND=0 spec_perseus/spec_gpu.sbatch
#   (H200: sbatch -p mit_normal_gpu -G h200:1 --export=... spec_perseus/spec_gpu.sbatch)
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
module load cuda/13.1.0
WIN=${WIN:-gsm8k_588}
CAP_ROUND=${CAP_ROUND:-0}
TAG=${TAG:-${WIN}_r${CAP_ROUND}}
PLAN=bootstrap_placements/spec_$TAG
OUT=${OUT:-$R/gpu/$TAG}
mkdir -p "$OUT"
# perseus reads many runtime flags at import (pcmm's PF_PCMM_RAISE*): the process must start under the plan's runtime
RT_PLAN="$(sed -n 's/^runtime=//p' "$PLAN/PLAN_CMD.txt")"
[ -n "$RT_PLAN" ] || { echo "[job] no runtime= in $PLAN/PLAN_CMD.txt" >&2; exit 2; }
echo "[job] $(hostname) gpu=$(gpu_info) plan=$PLAN"
env $RT_PLAN $PY -m perseus.examples.llama.run_spec --window "$W/$WIN.npz" --configs "$CFG_VERIFY" --plan "$PLAN" \
    --round "$CAP_ROUND" --repeat "${REPEAT:-3}" ${GRAPHS:+--graphs} --work-dir "$OUT/work" \
    --out "$OUT/verify_${SLURM_JOB_ID:-local}.json"
