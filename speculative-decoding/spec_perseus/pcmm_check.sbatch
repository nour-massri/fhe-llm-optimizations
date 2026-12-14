#!/bin/bash
#SBATCH -J spec-pcmmchk
#SBATCH -p mit_preemptable
#SBATCH -c 16
#SBATCH --mem=128G
#SBATCH -t 01:30:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/pcmmchk-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/pcmmchk-%j.err
# pc-check pcmm on the patched PCMM: the digit GEMM against the exact integer products, an unsliced Llama shape
# (both row sets, and the whole product against the host twin) and the round's embedding (32 input blocks: a dot
# length past the i32 bound, so sliced; the B rows, whose host reference is tractable).
#   sbatch -G rtx_pro_6000:1 spec_perseus/pcmm_check.sbatch      (after sync_perseus.sh)
set -euo pipefail
S=/orcd/scratch/orcd/011/iwk
cd "$S/perseus-spec"
module load cuda/13.1.0
export CUDA_HOME=${CUDA_HOME:-/orcd/software/core/001/pkg/cuda/13.1.0}
export PERSEUS_CORE_ARCH=${PERSEUS_CORE_ARCH:-89;90;120} PC_NVCC_JOBS=${SLURM_CPUS_PER_TASK:-16}
export CARGO_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-16}
export RUSTUP_HOME=$S/perseus-pack/.rustup CARGO_HOME=$S/perseus-pack/.cargo PATH=$S/perseus-pack/.cargo/bin:$PATH
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
t0=$(date +%s)
cargo build --release -p pc-tools --bin pc-check
echo "[chk] pc-check built in $(( $(date +%s) - t0 ))s"
B=target/release/pc-check
$B pcmm --shapes llama.down --twin llama.down
$B pcmm --shapes spec.embed --twin '' --b-only
echo "[chk] done in $(( $(date +%s) - t0 ))s"
