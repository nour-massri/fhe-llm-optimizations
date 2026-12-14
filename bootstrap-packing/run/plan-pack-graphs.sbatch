#!/bin/bash
# One RTX PRO 6000. Post-placement refresh packs (pc-program plan::Pack) on the layer-norm-off GPT-2 prefill plan:
# the plan as made, then the same plan with packs, both on this build.
#SBATCH -J plan-pack-graphs
#SBATCH -p mit_preemptable
#SBATCH -G rtx_pro_6000:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o plan-pack-graphs-%j.out
#SBATCH -e plan-pack-graphs-%j.err

set -euo pipefail
cd /orcd/scratch/orcd/011/iwk/perseus-pack
module load cuda/13.1.0
export CUDA_HOME=/orcd/software/core/001/pkg/cuda/13.1.0
export HF_HOME=/orcd/scratch/orcd/011/iwk/hf
export PIP_CACHE_DIR=/orcd/scratch/orcd/011/iwk/pip
export HF_HUB_CACHE="$HF_HOME/hub"
export RUSTUP_HOME=/home/iwk/orcd/scratch/perseus-pack/.rustup
export CARGO_HOME=/home/iwk/orcd/scratch/perseus-pack/.cargo
export PATH="$CARGO_HOME/bin:$PATH"
export PERSEUS_CORE_ARCH=120 PC_NVCC_JOBS=8
source .venv/bin/activate

W="$HF_HOME/perseus/models/openai-community/gpt2/classic/weights.bin.zip"
CFG="configs/model/approximation/gpt2_base_n32_pf_cms/configs.json"
BASE="bootstrap_placements/gpt2_prefill128_lnoff"
PK="bootstrap_placements/gpt2_prefill128_lnoff_pk"
GRAPH="/orcd/scratch/orcd/011/iwk/pack-ln-e2e/full-off"
OUT="/orcd/scratch/orcd/011/iwk/plan-pack-graphs"
mkdir -p "$OUT"

echo "[pk] build"
maturin develop 2>&1 | tail -2
cargo test -p pc-program --test unit 2>&1 | grep "test result"

rm -rf "$PK"
cp -r "$BASE" "$PK"
rm -f "$PK"/*.program.json
python -m perseus.plan.packs "$PK" "$GRAPH"

while IFS= read -r kv; do
  export "$kv"
done < <(python - "$BASE/PLAN_CMD.txt" <<'PY'
import shlex, sys
for line in open(sys.argv[1]):
    if line.startswith("runtime="):
        for tok in shlex.split(line[len("runtime="):]):
            print(tok)
        break
else:
    raise SystemExit("no runtime= line")
PY
)
export SM_PACK_BTS=0 CHEB_PACK_BTS=0 PACK_DENSE_STC=0
export PF_PCMM_CALIB_IN="$BASE/pcmm_calib.json" WEIGHTS_PATH="$W" CONFIGS_PATH="$CFG"
nvidia-smi --query-gpu=name,memory.total --format=csv

run() {
  local tag="$1" plan="$2"; shift 2
  echo "[pk] RUN $tag"
  rm -rf "$OUT/run-$tag"
  PC_PACK_CF_SPREAD=3 python -m perseus.examples.gpt2.run_prefill --tokens 128 --layers 12 --random-ids 1 \
    --repeat 3 --weights "$W" --configs "$CFG" --plan "$plan" --work-dir "$OUT/run-$tag" \
    --set SM_PACK_BTS=0 --set CHEB_PACK_BTS=0 --graphs "$@" 2>&1 | grep -E "SUMMARY|tail:|plan packs|rror|Traceback|forward [0-9]" || true
}
run base-graphs "$BASE"
run pack-graphs "$PK"
run base-graphs-tail "$BASE" --tail
run pack-graphs-tail "$PK" --tail
echo "[pk] DONE"
