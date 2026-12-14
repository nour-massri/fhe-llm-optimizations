#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 || ( $# == 1 && "$1" != --model ) ]]; then
    echo "Usage: ./llama/setup.sh [--model]" >&2
    exit 1
fi
cd "$(dirname "$0")"
mkdir -p build
repo=$PWD
cerium=${CERIUM_ROOT:-"$repo/build/Cerium"}
pin=6b487041f69bcd04fb2138b8be87635ddeb128d6
if [[ ! -e "$cerium" ]]; then
    git clone https://github.com/CMU-CAOS/Cerium.git "$cerium"
    git -C "$cerium" checkout --detach "$pin"
fi
cerium=$(cd "$cerium" && pwd)
if [[ $(git -C "$cerium" rev-parse HEAD) != "$pin" ]]; then
    echo "Use a Cerium checkout at $pin." >&2
    exit 1
fi

git -C "$cerium" submodule update --init --recursive
(
    cd "$cerium"
    docker build -t cerium/build-cu13.3:v1 docker/
    bash build_cerium.sh 89
)

# The upstream Docker image also contains Python 3.10. Use the ABI of the bindings.
venv="$cerium/venv_cerium"
docker run --rm --user "$(id -u):$(id -g)" -v "$cerium:$cerium" -w "$cerium" \
    cerium/build-cu13.3:v1 bash -e -c '
        if [[ -x "$1/bin/python" ]]; then
            "$1/bin/python" -c "import sys; assert sys.version_info[:2] == (3, 12), \"Cerium needs a Python 3.12 environment\""
        else
            # The remappable-weight script checks bin/python3 on the host, outside Docker.
            python3.12 -m venv --copies "$1"
        fi
        "$1/bin/python" -m pip install --no-cache-dir -r requirements.txt pyarrow==26.0.1
    ' _ "$venv"

binding="$cerium/build/prefill-binding"
if [[ ! -f "$binding/manifest.json" ]]; then
    staging=$(mktemp -d "$cerium/build/.prefill-binding.XXXXXX")
    trap 'rm -rf -- "$staging"' EXIT
    docker run --rm --user "$(id -u):$(id -g)" \
        -v "$cerium:$cerium" -v "$repo:$repo:ro" \
        cerium/build-cu13.3:v1 "$venv/bin/python" \
        "$repo/runtime/build_binding.py" --root "$cerium" --output "$staging/binding"
    mv -T "$staging/binding" "$binding"
fi

if [[ -n "${HF_TOKEN:-}" ]]; then
    bash "$cerium/benchmarks/llama/download_llama.sh"
else
    echo "Use the native Llama 3.1 8B checkpoint in $cerium/benchmarks/llama/llama_models/model_weights/Llama3.1-8B"
fi

if [[ ${1:-} == --model ]]; then
    cd "$cerium/benchmarks/llama"
    bash generate_packed_inputs.sh
    bash generate_packed_weights.sh
    bash compile_llama_cerium.sh
    CUDA_ARCHITECTURES=89 bash build_llama_cuda.sh
    TOTAL_BLOCKS=32 BATCH_SIZE=4 bash generate_remapables.sh
fi
