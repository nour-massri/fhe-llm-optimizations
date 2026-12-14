#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 || ( "$1" != dense && "$1" != streaming ) ]]; then
    echo "Usage: $0 {dense|streaming} CERIUM_CHECKOUT FIXTURE RUN_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cerium=$(cd "$2" && pwd)
mkdir "$4"
run=$(cd "$4" && pwd)
export TZ=UTC
entry=4096
registers=12288
if [[ "$1" == dense ]]; then
    entry=16384
    registers=24576
fi
gcc -O2 -g -Wall -Wextra -shared -fPIC "$here/cuda_allocations.c" -o "$run/cuda_allocations.so" -ldl -pthread
status=0
CERIUM_ALLOCATION_LEDGER="$run/allocations.tsv" LD_PRELOAD="$run/cuda_allocations.so" \
    python "$here/../attention/run.py" --cerium "$cerium" --fixture "$3" --case native \
        --schedule "$1" --context 1024 --entry-vregs "$entry" --profile --warmups 0 \
        --repeats 1 --output "$run/case" || status=$?
if [[ "$status" != 0 && ! -f "$run/case/result/measurement.json" ]]; then
    exit "$status"
fi
python "$here/resolve_ledger_symbols.py" "$run/allocations.tsv" \
    "$cerium/build/cerium/runtime/libCeriumRuntime.so" > "$run/allocations.symbols.tsv"
python "$here/analyze_allocations.py" --case "$run/case/result" --ledger "$run/allocations.tsv" \
    --symbols "$run/allocations.symbols.tsv" --vregs "$registers" --output "$run/allocations.json"
gzip -1 "$run/case/result/cuda-trace.json"
python "$here/trace.py" "$run/case/result/cuda-trace.json.gz" > "$run/trace.json"
exit "$status"
