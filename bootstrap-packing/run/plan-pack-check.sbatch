#!/bin/bash
# One GPU. Device check of the plan-pack lowering: z = a + X^32 b on two 512-periodic values, the 1024 SparseB refresh,
# the host unpack; each step's decrypted error, real and complex payloads (pc-bench bts --all --pack-check).
#SBATCH -J plan-pack-check
#SBATCH -p mit_preemptable
#SBATCH -G rtx_pro_6000:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 01:00:00
#SBATCH -o plan-pack-check-%j.out
#SBATCH -e plan-pack-check-%j.err

set -euo pipefail
cd /orcd/scratch/orcd/011/iwk/perseus-pack
module load cuda/13.1.0
export CUDA_HOME=/orcd/software/core/001/pkg/cuda/13.1.0
export RUSTUP_HOME=/home/iwk/orcd/scratch/perseus-pack/.rustup
export CARGO_HOME=/home/iwk/orcd/scratch/perseus-pack/.cargo
export PATH="$CARGO_HOME/bin:$PATH"
export PERSEUS_CORE_ARCH=120 PC_NVCC_JOBS=8
nvidia-smi --query-gpu=name,memory.total --format=csv

cargo build --release -p pc-tools --bin pc-bench 2>&1 | grep -E "^(error|warning: unused)|Finished" | head -40
for ca in "14 20" "14 1" "15 20"; do
  set -- $ca; cf=$1; amp=$2
  echo "[check] PC_PACK_CF=$cf PC_PACK_AMP_B=$amp"
  PC_PACK_CF=$cf PC_PACK_AMP_B=$amp target/release/pc-bench bts --all --routes 512,1024 --k 2 --pack-check 2>&1 | grep -E "^\[pack\]|error|panicked"
done
echo "[check] DONE"
