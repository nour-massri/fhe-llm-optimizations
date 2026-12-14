#!/bin/bash
#SBATCH -J spec-decode
#SBATCH -p mit_preemptable
#SBATCH --requeue
#SBATCH -G rtx_pro_6000:1
#SBATCH -c 16
#SBATCH --mem=320G
#SBATCH -t 08:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/decode-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/decode-%j.err
# The baseline: Llama-3.1-8B-Instruct encrypted decode (the shipped ctx-512 window plans), teacher-forced on a window's
# prompt + greedy continuation. PPS: plain-prefix lengths (positions 0..PP-1 in plaintext, the encrypted decode from PP
# for N positions), one run each; the s/token at the verify rounds' contexts.
#   sbatch --export=ALL,WIN=gsm8k_588,PPS="117 200" spec_perseus/decode.sbatch
set -euo pipefail
source /orcd/scratch/orcd/011/iwk/perseus-spec/spec_perseus/common.sh
module load cuda/13.1.0
WIN=${WIN:-gsm8k_588}
PPS=${PPS:-117 200}
N=${N:-8}
OUT=$R/decode/$WIN
mkdir -p "$OUT"
WINDOWS=$(for b in 16 128 256 384 512; do printf '%s:bootstrap_placements/llama31_8b_decode_ctx512_w%s,' $b $b; done)
CFG=$(sed -n 's/^configs=//p' bootstrap_placements/llama31_8b_decode_ctx512_w128/PLAN_CMD.txt | cut -d' ' -f1)
echo "[job] $(hostname) gpu=$(gpu_info) win=$WIN pps=[$PPS] n=$N configs=$CFG"
# STAGES=1: every stage timed alone between device syncs (decode_stages.py), the tail (final norm + LM head) apart
RUN="-m perseus.examples.llama.run_decode"
SUF=""
if [ -n "${STAGES:-}" ]; then RUN="spec_perseus/decode_stages.py"; SUF="_stages"; fi
for pp in $PPS; do
    t0=$(date +%s)
    $PY $RUN --model "$MODEL" --window "$W/${WIN}_window.npy" --tokens $((pp + N)) \
        --plain-prefix "$pp" --plan-windows "${WINDOWS%,}" --configs "$CFG" --force 2>&1 | tee "$OUT/decode_pp${pp}${SUF}.log"
    echo "[job] pp=$pp done in $(( $(date +%s) - t0 ))s"
done
