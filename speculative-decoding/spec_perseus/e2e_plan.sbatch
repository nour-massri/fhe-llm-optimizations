#!/bin/bash
#SBATCH -J spec-round
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=320G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/round-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/round-%j.err
# The non-interactive speculative rounds (spec_e2e) planned and run on the GPU. STAGES (in order):
#   calib    the CPU twin, 32 layers, ROUNDS rounds, exact PCMM: every linear's max |y|, merged with the verify plan's
#   capture  the twin under that calibration: every round stage's graph, its inputs' sources, the PCMM stamps
#   plan     plan_round.py: the stages one at a time (verify recipe; the argmax stages on the TFHE argmax recipe)
#   gpu      planned_round.py: the twin records the rounds, every stage a Program on one Session (needs -G)
#   sbatch --export=ALL,WIN=mbpp_235,ROUNDS=2,STAGES="calib capture plan" spec_perseus/e2e_plan.sbatch
#   sbatch -p mit_normal_gpu -G rtx_pro_6000:1 --export=ALL,WIN=mbpp_235,ROUNDS=2,STAGES=gpu spec_perseus/e2e_plan.sbatch
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
WIN=${WIN:-mbpp_235}
ROUNDS=${ROUNDS:-2}
STAGES=${STAGES:-calib capture plan}
TAG=${TAG:-${WIN}_r${ROUNDS}}
VPLAN=${VPLAN:-bootstrap_placements/spec_mbpp_235_inst}
APLAN=${APLAN:-bootstrap_placements/llama_tfhe_argmax_vrt}
OUT=$R/round/$TAG
GR=$P/graphs/e2e_$TAG
NAME=e2e_$TAG
mkdir -p "$OUT"
SNAP=$HF_HOME/hub/models--z-lab--LLaMA3.1-8B-Instruct-DFlash-UltraChat/snapshots/d3af30def9601abdd10810aba220d692f0e803f0
DCFG=${DCFG:-$S/dflash-accept/results_fhe/configs_llama_cheb.json}
# one runtime for every stage: the verify plan's line with the TFHE argmax's StC-first route (llama_tfhe_argmax_vrt)
RT="$(sed -n 's/^runtime=//p' "$APLAN/PLAN_CMD.txt")"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
export PF_SELECT_SIGN=${PF_SELECT_SIGN:-$(sed -n 's/^sign=//p' "$APLAN/PLAN_CMD.txt")}
COMMON=(--window "$W/$WIN.npz" --model "$MODEL" --configs "$CFG_VERIFY" --drafter "$SNAP" --drafter-configs "$DCFG"
        --rounds "$ROUNDS")
echo "[job] $(hostname) stages=[$STAGES] win=$WIN rounds=$ROUNDS gpu=$(gpu_info) restart=${SLURM_RESTART_COUNT:-0}"
# a requeued (preempted) job keeps the stages it finished: a stage's last file marks it done
mkdir -p "$OUT/done"
[ "${SLURM_RESTART_COUNT:-0}" -gt 0 ] && RESUME=1
for st in $STAGES; do
    t0=$(date +%s)
    if [ -n "${RESUME:-}" ] && [ -e "$OUT/done/$st" ] && [ "$st" != gpu ]; then
        echo "[job] stage $st already done (requeue)"; continue
    fi
    case $st in
    calib)
        rm -f "$OUT/pcmm_calib_raw.json"
        rc=0
        env $RT PF_PCMM_CALIB="$OUT/pcmm_calib_raw.json" $PY -m perseus.examples.llama.spec_e2e "${COMMON[@]}" \
            --plan "$VPLAN" --out "$OUT/calib.json" || rc=$?
        # 3: the twin ran but its tokens left greedy (logged per round); the stages are still the round's to plan
        [ $rc -eq 0 ] || [ $rc -eq 3 ] || exit $rc
        $PY - "$VPLAN/pcmm_calib.json" "$OUT/pcmm_calib_raw.json" "$OUT/pcmm_calib.json" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
out = {k: max(a.get(k, 0.0), b.get(k, 0.0)) for k in set(a) | set(b)}
json.dump(out, open(sys.argv[3], "w"), indent=1, sort_keys=True)
print(f"[job] calibration: {len(out)} linears ({len(set(b) - set(a))} new)")
PY
        ;;
    capture)
        rm -rf "$GR"
        rc=0
        env $RT PF_PCMM_CALIB_IN="$OUT/pcmm_calib.json" $PY -m perseus.examples.llama.spec_e2e "${COMMON[@]}" \
            --plan "$VPLAN" --capture "$GR" --out "$OUT/capture.json" || rc=$?
        [ $rc -eq 0 ] || [ $rc -eq 3 ] || exit $rc
        ls "$GR" | wc -l ;;
    plan)
        env $RT $PY -m perseus.examples.llama.plan_round --graphs "$GR" --vrecipe "$VPLAN" --arecipe "$APLAN" \
            --out "$NAME" --runtime "$RT" --configs "$CFG_VERIFY" --calib "$OUT/pcmm_calib.json" ${RESUME:+--resume} ;;
    gpu)
        module load cuda/13.1.0
        env $RT PF_PCMM_CALIB_IN="$OUT/pcmm_calib.json" $PY -m perseus.examples.llama.planned_round "${COMMON[@]}" \
            --vplan "bootstrap_placements/${NAME}_v" --aplan "bootstrap_placements/${NAME}_a" --stages "$GR/stages.json" \
            --repeat "${REPEAT:-2}" --work-dir "${WORK:-$OUT/work}" --record-cache "$OUT/record.pkl" \
            --out "$OUT/gpu_${SLURM_JOB_ID:-local}.json" ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
    esac
    touch "$OUT/done/$st"
    echo "[job] stage $st done in $(( $(date +%s) - t0 ))s"
done
