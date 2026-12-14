"""Graph-dir edits for planning drafter captures the planner refuses as they are.

    python speculative-decoding/dflash_fhe/graph_tools.py subset graphs/b10_draft graphs/b10_draft_l1 --first 1
    python speculative-decoding/dflash_fhe/graph_tools.py floor graphs/b10_draft graphs/b10_draft_l0f --block 0 --mag 1.0

`subset`: the blocks from `--first` on, symlinked (plan them with FIRST_ENTRY_LEVEL / FIRST_ENTRY_DEG set to the
exit of the block before). `floor`: one block (`--block -1`: all) whose all-zero outputs carry `--mag` instead, so
the planner may refresh them (it refuses a site without a magnitude). Zero outputs are public zeros: layer 0's mask
rows, and at b = 10 the empty lanes of the second query chunk; a refresh the plan puts on one is not needed (the
plan's count is then an upper bound).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil


def _blocks(src):
    return {int(re.search(r"block_(\d+)$", p).group(1)): p for p in glob.glob(os.path.join(src, "block_*"))}


def _top_files(src, dst):
    os.makedirs(dst, exist_ok=True)
    for f in ("capture_config.json", "capture_env.json", "rot_steps.json"):
        if os.path.exists(os.path.join(src, f)):
            shutil.copy(os.path.join(src, f), dst)


def subset(src, dst, first):
    _top_files(src, dst)
    for b, p in sorted(_blocks(src).items()):
        if b >= first:
            os.symlink(os.path.abspath(p), os.path.join(dst, f"block_{b}"))


def floor(src, dst, block, mag):
    """dst: src's blocks, block `block` (-1: every block) rewritten with zero magnitudes floored; returns the nodes
    changed."""
    _top_files(src, dst)
    n = 0
    for b, p in sorted(_blocks(src).items()):
        if block not in (-1, b):
            os.symlink(os.path.abspath(p), os.path.join(dst, f"block_{b}"))
            continue
        os.makedirs(os.path.join(dst, f"block_{b}"), exist_ok=True)
        for f in os.listdir(p):
            if f != "graph.json":
                shutil.copy(os.path.join(p, f), os.path.join(dst, f"block_{b}"))
        g = json.load(open(os.path.join(p, "graph.json")))
        for node in g["nodes"]:
            if node.get("output") and node.get("output_max_abs") == 0.0:
                node["output_max_abs"] = node["output_max_dev"] = mag
                n += 1
        with open(os.path.join(dst, f"block_{b}", "graph.json"), "w") as f:
            json.dump(g, f)
    return n


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("subset")
    s.add_argument("src"); s.add_argument("dst"); s.add_argument("--first", type=int, required=True)
    f = sub.add_parser("floor")
    f.add_argument("src"); f.add_argument("dst"); f.add_argument("--block", type=int, default=0)
    f.add_argument("--mag", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.cmd == "subset":
        subset(a.src, a.dst, a.first)
    else:
        print(f"[graph_tools] {floor(a.src, a.dst, a.block, a.mag)} zero-magnitude outputs floored to {a.mag}")


if __name__ == "__main__":
    main()
