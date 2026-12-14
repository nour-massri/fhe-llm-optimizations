#!/bin/bash
# Clean upstream Perseus (PERSEUS_REV) with ../perseus.patch applied, rsynced to the cluster.
#   PERSEUS=/path/to/perseus bash speculative-decoding/spec_perseus/sync_perseus.sh
# PERSEUS is a clone of https://github.com/gladia-research-group/perseus that contains PERSEUS_REV.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
P=${PERSEUS:?set PERSEUS to a Perseus clone}
REV=${PERSEUS_REV:-d1728ff6}
HOST=${HOST:-engaging}
S=${S:-/orcd/scratch/orcd/011/iwk}
DEST=${DEST:-$S/perseus-spec}
SRC=$(mktemp -d /tmp/perseus-spec-src.XXXX)
trap 'rm -rf "$SRC"' EXIT
git -C "$P" archive "$REV" | tar -x -C "$SRC"
(cd "$SRC" && git apply "$HERE/../perseus.patch")
rsync -a --delete-after --exclude .venv --exclude target --exclude .cargo --exclude .rustup --exclude graphs \
    --exclude 'python/perseus/_pc*.so' --exclude 'python/perseus/.cache' --exclude '*.out' --exclude '*.err' \
    --exclude work --exclude results --exclude spec_perseus --exclude 'bootstrap_placements/spec_*' --exclude 'bootstrap_placements/llama_tfhe*' \
    --exclude 'bootstrap_placements/e2e_*' \
    "$SRC/" "$HOST:$DEST/"
rsync -a "$HERE/" "$HOST:$DEST/spec_perseus/"
echo "synced $REV + perseus.patch to $HOST:$DEST"
