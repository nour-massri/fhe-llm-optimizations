#!/bin/bash
#SBATCH -J dflash-plan
#SBATCH -p mit_normal
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH -o dflash-plan-%j.out
#SBATCH -e dflash-plan-%j.err
# Submit from the repo root: sbatch speculative-decoding/dflash_fhe/plan.sbatch <graph dir> <plan name>
# The Llama decode recipe of make_plan.sh (tH = 256: sparse routes 256 and 1) on a twin capture (twin.sbatch);
# the plan lands in perseus-dflash/bootstrap_placements/<plan name>, its counts next to the graph (counts.json).
# PREP="<graph_tools.py args>" first builds the graph dir (e.g. PREP="floor <src> <graph dir> --block 0").
# PLAN_RESUME=1: a requeued (preempted) job restarts at the block it was planning.
set -euo pipefail
S=/orcd/scratch/orcd/011/iwk
G=${1:?graph dir}; O=${2:?plan name}
cd "${SLURM_SUBMIT_DIR:-$PWD}"
module load cuda/13.1.0
export CUDA_HOME=/orcd/software/core/001/pkg/cuda/13.1.0
export PYTHON=$S/perseus-pack/.venv/bin/python DECODER_TH=256 PLAN_RESUME=${PLAN_RESUME:-1}
if [ -n "${PREP:-}" ] && [ ! -d "$G" ]; then "$PYTHON" speculative-decoding/dflash_fhe/graph_tools.py $PREP; fi
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
SRC=$PWD
bash "$S/perseus-dflash/python/perseus/examples/llama/make_plan.sh" "$G" "$O"
cd "$SRC"
PYTHONPATH=$S/perseus-dflash/python "$PYTHON" speculative-decoding/dflash_fhe/count_bts.py --graph "$G" \
    --plan "$S/perseus-dflash/bootstrap_placements/$O" --out "$G/counts.json"
