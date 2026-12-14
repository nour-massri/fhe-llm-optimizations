#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

usage() {
    echo "Usage: ./llama/run.sh [check|circuits|combined|preliminary|maximum|qk|self-fill|direct|all|capacity|replays|traces|profile|model|shell] [OUTPUT_DIR]"
}

mode=${1:-circuits}
if (( $# > 2 )) || [[ $# == 2 && ("$mode" == check || "$mode" == shell) ]]; then
    usage >&2
    exit 1
fi
case "$mode" in
    -h|--help) usage; exit 0 ;;
    check) exec python3 scripts/check_results.py ;;
    circuits|combined|preliminary|maximum|qk|self-fill|direct|all|capacity|replays|traces|profile|model|shell) ;;
    *) usage >&2; exit 1 ;;
esac

cerium=${CERIUM_ROOT:-"$PWD/build/Cerium"}
if [[ ! -f "$cerium/build/prefill-binding/manifest.json" ]]; then
    echo "Run ./llama/setup.sh first to build Cerium." >&2
    exit 1
fi
cerium=$(cd "$cerium" && pwd)
mounts=(-v "$PWD:$PWD")
if [[ "$cerium" != "$PWD/"* ]]; then mounts+=(-v "$cerium:$cerium"); fi
if [[ "$mode" == profile || "$mode" == model ]]; then
    if [[ ! -d "$cerium/benchmarks/llama/llama_plaintexts" ]]; then
        echo "Run ./llama/setup.sh --model to prepare all 32 blocks." >&2
        exit 1
    fi
    command=(bash profiling/profile.sh "${2:-build/$mode}" "$mode")
elif [[ "$mode" == traces ]]; then
    command=(bash profiling/traces.sh "${2:-build/traces}")
elif [[ "$mode" == shell ]]; then
    mounts+=(-it)
    command=(bash)
else
    command=(python scripts/reproduce_attention.py "$mode" "${2:-build/$mode}")
fi
exec docker run --rm --gpus all --user "$(id -u):$(id -g)" "${mounts[@]}" -w "$PWD" \
    -e TZ=UTC -e "CERIUM_ROOT=$cerium" -e HOME=/tmp -e "HF_HOME=$PWD/build/huggingface" \
    -e "PYTHONPATH=$cerium/build/prefill-binding/python:$cerium/build/cerium/python:$cerium" \
    -e "LD_LIBRARY_PATH=$cerium/build/cerium/runtime" \
    cerium/build-cu13.3:v1 bash -c 'source "$CERIUM_ROOT/venv_cerium/bin/activate" && exec "$@"' _ "${command[@]}"
