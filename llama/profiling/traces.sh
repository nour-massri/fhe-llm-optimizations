#!/usr/bin/env bash
set -euo pipefail

out=$1
if [[ -e "$out" ]]; then
    echo "$out already exists. Choose a new output directory." >&2
    exit 1
fi
python scripts/make_fixture.py --cerium "$CERIUM_ROOT" --output "$out/prefix.npz"
status=0
for schedule in dense streaming; do
    code=0
    bash profiling/run_attention.sh "$schedule" "$CERIUM_ROOT" "$out/prefix.npz" "$out/$schedule" || code=$?
    if [[ "$code" == 2 && -s "$out/$schedule/trace.json" ]]; then
        status=2
    elif [[ "$code" != 0 ]]; then
        exit "$code"
    fi
done

code=0
python attention/run.py --fixture "$out/prefix.npz" --output "$out/repacked" \
    --case combined --key 1 --profile || code=$?
if [[ "$code" == 2 && -s "$out/repacked/result/measurement.json" ]]; then
    status=2
elif [[ "$code" != 0 ]]; then
    exit "$code"
fi
gzip -1 "$out/repacked/result/cuda-trace.json"
python profiling/trace.py "$out/repacked/result/cuda-trace.json.gz" > "$out/repacked/trace.json"
exit "$status"
