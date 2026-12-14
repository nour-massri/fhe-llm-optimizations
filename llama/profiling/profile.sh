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

if [[ ${2:-profile} == model ]]; then
    # Collect wall times without profiler or allocation hooks.
    online="$stage/online"
    mkdir "$online"
    measure() {
        python profiling/full_model.py --root "$CERIUM_ROOT" --stage "$stage" \
            --fixture "$stage/prefix.npz" --output "$online/context-$1-$2" --flat-case --check-circuit \
            --contexts "$1" --layers 32 --chunk-layers 4 --schedules "$2" \
            --warmups 0 --repeats 1 --trials 1 --share-immutable "${@:3}"
    }
    measure 128 dense
    for schedule in dense streaming; do
        regs=16384
        if [[ "$schedule" == streaming ]]; then regs=8192; fi
        build="$stage/context-build-4-8-$schedule"
        python profiling/full_program.py --root "$CERIUM_ROOT" --output "$build" \
            --tiles 8 --layers 4 --schedule "$schedule" --vregs "$regs" --reusable
        bash profiling/build_functions.sh "$CERIUM_ROOT" "$build"
        measure 1024 "$schedule" --reusable
    done
    python scripts/model_summary.py "$online"
fi
