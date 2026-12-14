#!/bin/bash
#SBATCH -J spec-fake
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -c 16
#SBATCH --mem=192G
#SBATCH -t 12:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/fake-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/fake-%j.err
# The verify round on the CPU twin (numpy fake, no GPU), then its plan. STAGES (in order, default all but smoke):
#   prep     the 32 layers' PCMM weight caches, NPREP processes in parallel (once per checkpoint)
#   smoke    2 layers, 2 rounds, exact PCMM (shift 0): the cached verify vs a recompute of the whole context
#   calib    32 layers, the prompt + ROUNDS rounds, exact PCMM: every linear's max |y| (pcmm_calib.json), the
#            twin's greedy acceptance against the plaintext trace and (ORACLE=1) its per-position top-1 / KL against
#            the fp32 HF model
#   capture  32 layers under the calibration: round CAP_ROUND's block graphs + magnitudes + PCMM stamps
#   plan     make_plan.sh prefill on the capture (the shipped prefill recipe, the verify runtime)
#   sbatch --export=ALL,WIN=gsm8k_588,STAGES=smoke spec_perseus/spec_fake.sbatch
#   sbatch --export=ALL,WIN=gsm8k_588,ROUNDS=4,CAP_ROUND=0 spec_perseus/spec_fake.sbatch
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
WIN=${WIN:-gsm8k_588}
STAGES=${STAGES:-calib capture plan}
ROUNDS=${ROUNDS:-4}
CAP_ROUND=${CAP_ROUND:-0}
TAG=${TAG:-${WIN}_r${CAP_ROUND}}
OUT=$R/fake/$TAG
GR=$P/graphs/spec_$TAG
PLAN=spec_$TAG
mkdir -p "$OUT"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16} OPENBLAS_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
echo "[job] $(hostname) stages=[$STAGES] win=$WIN rounds=$ROUNDS cap_round=$CAP_ROUND"
echo "[job] RT_VERIFY=$RT_VERIFY"
echo "[job] CFG_VERIFY=$CFG_VERIFY"
for st in $STAGES; do
    t0=$(date +%s)
    case $st in
    prep)
        NPREP=${NPREP:-8}
        for k in $(seq 0 $((NPREP - 1))); do
            lo=$(( 32 * k / NPREP )); hi=$(( 32 * (k + 1) / NPREP ))
            OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 env $RT_VERIFY $PY -m perseus.examples.llama.run_spec \
                --window "$W/$WIN.npz" --configs "$CFG_VERIFY" --prep-pcmm "$lo:$hi" $(rt_sets) \
                > "$OUT/prep_$lo-$hi.log" 2>&1 &
        done
        wait
        tail -n 2 "$OUT"/prep_*.log ;;
    smoke)
        rm -f "$OUT/smoke_calib.json"
        env $RT_VERIFY PF_PCMM_CALIB="$OUT/smoke_calib.json" $PY -m perseus.examples.llama.run_spec --fake \
            --window "$W/$WIN.npz" --configs "$CFG_VERIFY" --layers 2 --rounds 2 --check-full \
            --out "$OUT/smoke.json" $(rt_sets) ;;
    diag)
        env $RT_VERIFY PF_PCMM_CALIB="$OUT/diag_calib.json" $PY -m perseus.examples.llama.run_spec --fake \
            --window "$W/$WIN.npz" --configs "$CFG_VERIFY" --rounds 0 --diag ${LAYERS:+--layers $LAYERS} \
            --out "$OUT/diag.json" $(rt_sets) ;;
    calib)
        rm -f "$OUT/pcmm_calib.json"
        env $RT_VERIFY PF_PCMM_CALIB="$OUT/pcmm_calib.json" $PY -m perseus.examples.llama.run_spec --fake \
            --window "$W/$WIN.npz" --configs "$CFG_VERIFY" --rounds "$ROUNDS" ${ORACLE:+--oracle} ${DIAG:+--diag} ${START:+--start-round $START} \
            --out "$OUT/calib.json" $(rt_sets) ;;
    capture)
        rm -rf "$GR"
        env $RT_VERIFY PF_PCMM_CALIB_IN="$OUT/pcmm_calib.json" $PY -m perseus.examples.llama.run_spec --fake \
            --window "$W/$WIN.npz" --configs "$CFG_VERIFY" --rounds $((CAP_ROUND + 1)) --capture "$GR" \
            --capture-round "$CAP_ROUND" --out "$OUT/capture.json" $(rt_sets)
        ls "$GR" | head -40 ;;
    plan)
        PYTHON=$PY PREFILL_RECIPE="$RECIPE_VERIFY PLAN_PCMM_STAMPS=$GR/pcmm_stamps.json" PREFILL_RUNTIME="$RT_VERIFY" \
            PREFILL_CONFIGS="$CFG_VERIFY" bash python/perseus/examples/llama/make_plan.sh "$GR" "$PLAN" prefill
        cp "$OUT/pcmm_calib.json" "bootstrap_placements/$PLAN/pcmm_calib.json"
        ls "bootstrap_placements/$PLAN" | head -40 ;;
    *) echo "unknown stage $st" >&2; exit 2 ;;
    esac
    echo "[job] stage $st done in $(( $(date +%s) - t0 ))s"
done
