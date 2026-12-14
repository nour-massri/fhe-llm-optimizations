#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 5 || ( "$1" != time && "$1" != memory ) ]]; then
    echo "Usage: $0 {time|memory} CERIUM_CHECKOUT PREPARED_STAGE FIXTURE RUN_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
mode=$1
cerium=$(cd "$2" && pwd)
stage=$(cd "$3" && pwd)
fixture=$4
mkdir "$5"
run=$(cd "$5" && pwd)
export TZ=UTC
export CERIUM_MEMORY_PROBES="$run/full32-1.probes.jsonl"
flags=()
if [[ "$mode" == time ]]; then
    flags+=(--profile)
else
    gcc -O2 -g -Wall -Wextra -shared -fPIC "$here/cuda_allocations.c" -o "$run/cuda_allocations.so" -ldl -pthread
fi
args=("$here/full_model.py" --root "$cerium" --stage "$stage" --fixture "$fixture"
      --output "$run/case" --contexts 128 --layers 32 --chunk-layers 4
      --trials 1 --warmups 0 --repeats 1 --share-immutable --schedules dense "${flags[@]}")
if [[ "$mode" == time ]]; then
    python "${args[@]}"
    python "$here/analyze_time32.py" "$run/case/context-128-trial-0-dense" "$run"
    python "$here/analyze_softmax32.py" "$run/case/context-128-trial-0-dense" "$run"
else
    CERIUM_ALLOCATION_LEDGER="$run/full32-1.tsv" LD_PRELOAD="$run/cuda_allocations.so" python "${args[@]}"
    python "$here/resolve_ledger_symbols.py" "$run/full32-1.tsv"         "$cerium/build/cerium/runtime/libCeriumRuntime.so" > "$run/full32-1.symbols.tsv"
    gzip -1 "$run/full32-1.tsv"
    python "$here/analyze_memory32.py" "$run" 1
    python "$here/memory_rows32.py" "$run/case/context-128-trial-0-dense" "$run"
fi
