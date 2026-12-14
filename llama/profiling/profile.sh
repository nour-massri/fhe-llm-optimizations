#!/usr/bin/env bash
set -euo pipefail

out=$1
if [[ -e "$out" ]]; then
    echo "$out already exists. Choose a new output directory." >&2
    exit 1
fi
mkdir -p "$out"
stage=$(cd "$out" && pwd)
build="$stage/full-build-4-1-dense"
python scripts/make_fixture.py --cerium "$CERIUM_ROOT" --output "$stage/prefix.npz"
python profiling/prepare_weights.py --root "$CERIUM_ROOT" --output "$stage/model-prepared"
python profiling/full_program.py --root "$CERIUM_ROOT" --output "$build" \
    --tiles 1 --layers 4 --schedule dense --vregs 4096
bash profiling/build_functions.sh "$CERIUM_ROOT" "$build"
for mode in time memory; do
    bash profiling/run_full.sh "$mode" "$CERIUM_ROOT" "$stage" "$stage/prefix.npz" "$stage/$mode"
done
