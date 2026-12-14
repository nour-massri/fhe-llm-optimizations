#!/usr/bin/env bash
# Set up a fresh checkout and run the paper experiments.
set -euo pipefail
cd "$(dirname "$0")"

mode=${1:-both}
if (( $# > 1 )) || [[ "$mode" != both && "$mode" != model && "$mode" != attention ]]; then
    echo "Usage: ./llama/reproduce.sh [both|model|attention]" >&2
    exit 1
fi
weights="${CERIUM_ROOT:-$PWD/build/Cerium}/benchmarks/llama/llama_models/model_weights/Llama3.1-8B"
if [[ -z "${HF_TOKEN:-}" ]]; then
    for file in consolidated.00.pth params.json tokenizer.model; do
        if [[ ! -s "$weights/$file" ]]; then
            echo "Set HF_TOKEN for setup or provide $weights/$file" >&2
            exit 1
        fi
    done
fi
run_dir="build/reproduction-$(date -u +%Y%m%d-%H%M%S)"
echo "Output directory: $PWD/$run_dir"
if [[ "$mode" == attention ]]; then
    ./setup.sh
else
    ./setup.sh --model
fi

# Preserve numerical failures while still running the remaining comparisons.
status=0
run_attention() {
    local code=0 result="${2:-summary.csv}"
    ./run.sh "$1" "$run_dir/$1" || code=$?
    if [[ "$code" == 2 && -s "$run_dir/$1/$result" ]]; then
        status=2
    elif [[ "$code" != 0 ]]; then
        exit "$code"
    fi
}
if [[ "$mode" != model ]]; then
    run_attention all
    run_attention capacity
    run_attention replays
    run_attention traces repacked/trace.json
fi
if [[ "$mode" != attention ]]; then
    ./run.sh model "$run_dir/model"
fi
echo "Results: $PWD/$run_dir"
exit "$status"
