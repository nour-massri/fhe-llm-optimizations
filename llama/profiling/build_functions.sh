#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "Usage: $0 CERIUM_CHECKOUT GENERATED_DIRECTORY" >&2
    exit 2
fi
cerium=$(cd "$1" && pwd)
generated=$(cd "$2" && pwd)
shopt -s nullglob
configs=("$generated"/*/compile_config)
(( ${#configs[@]} > 0 ))
for config in "${configs[@]}"; do
    folder=$(dirname "$config")
    name=$(basename "$folder")
    make_args=(-C "$cerium/benchmarks/llama" "FNAME=$name" "DIR=$folder"                "CUDA_ARCHITECTURES=${CUDA_ARCHITECTURES:-89}" "CXX=${CXX:-g++-12}")
    make "${make_args[@]}" build_dir output_dir
    make "${make_args[@]}" -j "${JOBS:-8}" all
done
