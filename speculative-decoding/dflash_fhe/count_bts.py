"""Bootstrap counts of captured drafter graphs and of their plans, per block (= drafter layer), by slot count.

    python speculative-decoding/dflash_fhe/count_bts.py --graph graphs/b16_draft [--plan bootstrap_placements/dflash_b16_draft]

Capture (eager, the twin's reactive policy): auto_bootstrap and deliberate_bootstrap nodes plus fired hints, each
with its route's slot count (args.route.slots: 0 = dense, else the sparse route's period). Plan
(block_<b>_placement.json): summary.total_bootstraps = placements + fired hints + deliberate nodes; the
placements' and hints' routes are the plan's `sparse_slots` (absent = dense), the deliberate nodes keep the
graph's route. Steps come from the scoped names (IMPL_SCOPED_NAMES=1: sc_blk<b>_<step>_..).
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re


def _blocks(graph_dir):
    out = {}
    for p in glob.glob(os.path.join(graph_dir, "block_*", "graph.json")):
        out[int(re.search(r"block_(\d+)", p).group(1))] = p
    return dict(sorted(out.items()))


def step_of(var):
    """The drafter step of a scoped name: ctx.qkv, ln1, attn.softmax, ...; '?' when unscoped."""
    m = re.match(r"sc_blk\d+_(.*)", var or "")
    if not m:
        return "?"
    parts = [p for p in m.group(1).split("_") if not re.fullmatch(r"\d+|~\d+", p)]
    parts = [re.sub(r"~\d+$", "", p) for p in parts]
    if not parts:
        return "?"
    return ".".join(parts[:2]) if parts[0] in ("attn", "ctx") and len(parts) > 1 else parts[0]


def _hist(items):
    h = collections.Counter()
    for slots in items:
        h["dense" if not slots else f"s{slots}"] += 1
    return dict(h)


def graph_counts(path):
    nodes = json.load(open(path))["nodes"]
    bts, delib = [], {}
    for n in nodes:
        op, args = n.get("op_type"), n.get("args") or {}
        if op in ("auto_bootstrap", "deliberate_bootstrap") or (op == "hint" and args.get("fired")):
            slots = int((args.get("route") or {}).get("slots", 0) or 0)
            var = n.get("output") or (n.get("inputs") or [""])[0]
            bts.append((op, slots, step_of(var)))
        if op == "deliberate_bootstrap":
            delib[n.get("output")] = int((args.get("route") or {}).get("slots", 0) or 0)
    by_step = collections.defaultdict(list)
    for _op, s, st in bts:
        by_step[st].append(s)
    return {"total": len(bts), "slots": _hist(s for _, s, _ in bts),
            "kind": dict(collections.Counter(op for op, _, _ in bts)),
            "by_step": {k: _hist(v) for k, v in sorted(by_step.items())}, "n_nodes": len(nodes)}, delib


def plan_counts(path, delib):
    j = json.load(open(path))
    s, ss = j["summary"], j.get("sparse_slots") or {}
    sites = [p["target_var"] for p in j.get("placements", [])] + list(j.get("hint_fire", []))
    slots = [int(ss.get(v, 0)) for v in sites] + list(delib.values())
    by_step = collections.defaultdict(list)
    for v in sites:
        by_step[step_of(v)].append(int(ss.get(v, 0)))
    for v, sl in delib.items():
        by_step[step_of(v)].append(sl)
    return {"total": int(s["total_bootstraps"]), "slots": _hist(slots), "placements": int(s["num_placements"]),
            "hints": int(s["num_hint_bootstraps"]), "deliberate": int(s["num_deliberate_bootstrap_nodes"]),
            "listed": len(slots), "by_step": {k: _hist(v) for k, v in sorted(by_step.items())},
            "exit_level": s.get("exit_level")}


def fmt(h):
    return " ".join(f"{k}:{h[k]}" for k in sorted(h, key=lambda k: (k != "dense", k)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", required=True)
    ap.add_argument("--plan", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = {"graph": a.graph, "plan": a.plan, "blocks": {}}
    for b, p in _blocks(a.graph).items():
        g, delib = graph_counts(p)
        rec = {"capture": g}
        pp = a.plan and os.path.join(a.plan, f"block_{b}_placement.json")
        if pp and os.path.exists(pp):
            rec["plan"] = plan_counts(pp, delib)
        rep["blocks"][b] = rec
        line = f"block {b}: capture {g['total']} ({fmt(g['slots'])})"
        if "plan" in rec:
            pl = rec["plan"]
            line += f" | plan {pl['total']} ({fmt(pl['slots'])}; {pl['placements']} placed, {pl['hints']} hints, " \
                    f"{pl['deliberate']} deliberate)"
        print(line)
        for key in ("capture", "plan"):
            if key in rec:
                print(f"    {key} by step: " + "; ".join(f"{k} {fmt(v)}" for k, v in rec[key]["by_step"].items()))
    for key in ("capture", "plan"):
        tot = [r[key] for r in rep["blocks"].values() if key in r]
        if tot:
            h = collections.Counter()
            for r in tot:
                h.update(r["slots"])
            n = sum(r["total"] for r in tot)
            rep[f"{key}_total"] = {"total": n, "slots": dict(h), "per_block": n / len(tot)}
            print(f"{key}: {n} over {len(tot)} blocks ({n / len(tot):.1f}/block): {fmt(h)}")
    if a.out:
        json.dump(rep, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
