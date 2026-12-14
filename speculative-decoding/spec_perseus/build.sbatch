#!/bin/bash
#SBATCH -J spec-build
#SBATCH -p mit_normal
#SBATCH -c 16
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o /orcd/scratch/orcd/011/iwk/spec-runs/logs/build-%j.out
#SBATCH -e /orcd/scratch/orcd/011/iwk/spec-runs/logs/build-%j.err
# The perseus-spec extension (perseus._pc) for H200 (sm_90) and RTX PRO 6000 (sm_120), in its own venv.
#   sbatch speculative-decoding/spec_perseus/build.sbatch      (after sync_perseus.sh; nvcc needs no GPU)
set -euo pipefail
S=/orcd/scratch/orcd/011/iwk
cd "$S/perseus-spec"
module load cuda/13.1.0
export CUDA_HOME=${CUDA_HOME:-/orcd/software/core/001/pkg/cuda/13.1.0}
export PERSEUS_CORE_ARCH=${PERSEUS_CORE_ARCH:-90;120} PC_NVCC_JOBS=${SLURM_CPUS_PER_TASK:-16}
export CARGO_BUILD_JOBS=${SLURM_CPUS_PER_TASK:-16}
# the perseus-pack toolchain (rust 1.99.1), shared
export RUSTUP_HOME=$S/perseus-pack/.rustup CARGO_HOME=$S/perseus-pack/.cargo PATH=$S/perseus-pack/.cargo/bin:$PATH
export PIP_CACHE_DIR=$S/pip
if [ ! -x .venv/bin/python ]; then
    echo "missing .venv: run spec_perseus/venv.sh on the login node first" >&2; exit 2
fi
source .venv/bin/activate
t0=$(date +%s)
maturin develop --release
python -c "import perseus._pc as p; print('perseus._pc OK', p.__file__)"
echo "build $(( $(date +%s) - t0 ))s arch=$PERSEUS_CORE_ARCH"
python -m pytest python/tests/test_spec_cpu.py python/tests/test_dflash_cpu.py -q --override-ini="addopts=" 2>&1 | tail -20 || true
