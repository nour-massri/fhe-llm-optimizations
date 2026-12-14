#!/bin/bash
#SBATCH -J spec-head
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 04:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/head-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/head-%j.err
# The Llama head's encrypted greedy argmax (examples.llama.tfhe_head, four TFHE-tournament tiles) on real logits.
# STAGES (in order): logits mirror capture plan (CPU) | gpu (needs -G). The plan reuses gpt2_tfhe_argmax_ship's
# recipe and runtime lines.
#   sbatch --export=ALL,STAGES="logits mirror capture plan" spec_perseus/head.sbatch
#   sbatch -G rtx_pro_6000:1 --export=ALL,STAGES=gpu spec_perseus/head.sbatch
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
STAGES=${STAGES:-logits mirror capture plan}
NAME=${NAME:-llama_tfhe_argmax}
REF=bootstrap_placements/gpt2_tfhe_argmax_ship/PLAN_CMD.txt
GR=graphs/$NAME
PLAN=bootstrap_placements/$NAME
OUT=$R/head
LG=$OUT/logits.npy
ORACLE=${ORACLE:-$S/hf/perseus/llama_oracle/spec_unsloth_Llama-3.1-8B-Instruct_302890131796.npy}
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
RT="${RT_OVERRIDE:-$(sed -n 's/^runtime=//p' "$REF")}"
# RT_OVERRIDE=verify: the verify plan's runtime line plus the argmax's STC-first flags (one session for the round)
if [ "${RT_OVERRIDE:-}" = verify ]; then
    RT="$(sed -n 's/^runtime=//p' bootstrap_placements/spec_mbpp_235_inst/PLAN_CMD.txt) FIDESLIB_BTS_STC_FIRST=2 FIDESLIB_BTS_STC_FIRST_CF=13 FIDESLIB_BTS_STC_FIRST_ROUTES=dense"
fi
RECIPE="$(sed -n 's/^recipe=//p' "$REF")"
# comparisons of >= 6000 heads as CKKS signs (gpt2_tfhe_argmax_ship_hyb512): a 4-tile tournament's TFHE slot
# sets otherwise exceed the session's 65536 positions
export PF_SELECT_SIGN=${PF_SELECT_SIGN:-hybrid:6000:0.5}
TWIN=44
sets() { for kv in $RT; do printf -- '--set %s ' "$kv"; done; }
echo "[job] $(hostname) stages=[$STAGES] gpu=$(gpu_info)"
for st in $STAGES; do
    t0=$(date +%s)
    case $st in
    logits)    # the last 16 positions of a cached fp32 window: one verify block's worth
        $PY -c "import numpy as np; a = np.load('$ORACLE'); np.save('$LG', a[-16:].astype(np.float64)); print(a[-16:].shape)" ;;
    mirror)
        $PY -m perseus.examples.llama.tfhe_head --mirror --logits "$LG" --n 16 ;;
    capture)
        rm -rf "$GR"
        $PY -m perseus.examples.llama.tfhe_head --fake --logits "$LG" --n 1 --capture "$GR" --twin-limit $TWIN $(sets)
        ls "$GR" ;;
    plan)
        env $RECIPE PYTHON=$PY bash python/perseus/examples/gpt2/make_plan.sh "$GR" "$NAME"
        sed -e "s#^graph=.*#graph=$GR#" \
            -e "s#^tool=.*#tool=python -m perseus.examples.llama.tfhe_head --fake --logits <logits.npy> --n 1 --capture $GR --twin-limit $TWIN (--set the runtime line); make_plan.sh (spec_perseus/head.sbatch)#" \
            "$REF" > "$PLAN/PLAN_CMD.txt"
        grep -q '^sign=' "$PLAN/PLAN_CMD.txt" || echo "sign=$PF_SELECT_SIGN" >> "$PLAN/PLAN_CMD.txt"
        ls "$PLAN" ;;
    gpu)
        module load cuda/13.1.0
        env $RT $PY -m perseus.examples.llama.tfhe_head --plan "$PLAN" --logits "$LG" --n 16 \
            --work-dir "$OUT/work_${SLURM_JOB_ID:-local}" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
    esac
    echo "[job] stage $st done in $(( $(date +%s) - t0 ))s"
done
