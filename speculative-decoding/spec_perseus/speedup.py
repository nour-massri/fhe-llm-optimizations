"""Speculative decoding speedup on Perseus from the measured pieces.

    speedup = T_decode * tau / (T_verify + T_draft)

T_decode: the encrypted decode's steady s/token (decode.sbatch: run_decode SUMMARY steady_median_s) at the verify
rounds' contexts; T_verify: one planned verify round on the GPU (spec_gpu.sbatch: run_spec's median wall, 32 blocks,
one complex ciphertext of 16 tokens on a K / V cache); T_draft: the DFlash drafter's round, `--draft-layers` Llama-shaped
layers on the same 16-token ciphertext, each priced as the verify's median block (an upper bound: the drafter's MLP is
12288 wide against the target's 14336); tau: tokens per round (accepted drafts + the bonus) of the packed policy
(make_windows.py's traces, per benchmark; `--tau` adds external ones, e.g. a larger plaintext acceptance study).

    python speedup.py --runs /orcd/scratch/orcd/011/iwk/spec-runs [--tau gsm8k=4.33,humaneval=4.75,...] [--out x.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st


def decode_points(runs):
    """{plain-prefix: (steady s/token, top1 hits / positions, log)} from decode/<win>/decode_pp<N>.log."""
    out = {}
    for f in sorted(glob.glob(os.path.join(runs, "decode", "*", "decode_pp*.log"))):
        txt = open(f, errors="replace").read()
        m = re.search(r"\[llama\] SUMMARY positions=(\d+) top1=(\d+)/(\d+).*?steady_median_s=([\d.]+)", txt)
        if not m:
            continue
        pp = int(re.search(r"decode_pp(\d+)\.log", f).group(1))
        toks = [float(x) for x in re.findall(r"\[llama\] pos\d+ top1=\d+ token=([\d.]+)s", txt)]
        out[pp] = {"s_per_token": float(m.group(4)), "top1": f"{m.group(2)}/{m.group(3)}", "token_s": toks, "log": f}
    return out


def verify_points(runs):
    out = []
    for f in sorted(glob.glob(os.path.join(runs, "gpu", "*", "verify_*.json"))):
        r = json.load(open(f))
        r["file"] = f
        out.append(r)
    return out


def taus(runs):
    """{dataset: [tokens per round of each window]} of the packed policy (make_windows.py's summary.json)."""
    s = json.load(open(os.path.join(runs, "windows", "summary.json")))
    out = {}
    for p in s["prompts"]:
        out.setdefault(p["dataset"], []).append(p["policies"]["packed"]["tokens_per_round"])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True)
    ap.add_argument("--draft-layers", type=int, default=5)
    ap.add_argument("--tau", default="", help="extra name=tau pairs (comma list)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    dec = decode_points(a.runs)
    ver = verify_points(a.runs)
    if not dec or not ver:
        print(f"missing pieces: {len(dec)} decode points, {len(ver)} verify rounds")
        return 1
    T_dec = st.median(d["s_per_token"] for d in dec.values())
    v = min(ver, key=lambda r: r["C"])
    T_ver = v["wall"]
    T_blk = st.median(v["block_s"])
    T_draft = a.draft_layers * T_blk
    tau = {k: st.mean(x) for k, x in taus(a.runs).items()}
    for kv in (x for x in a.tau.split(",") if x):
        k, x = kv.split("=")
        tau[k + " (ext)"] = float(x)
    rows = []
    for name, t in sorted(tau.items()):
        rows.append({"bench": name, "tau": t, "speedup": T_dec * t / (T_ver + T_draft),
                     "speedup_free_draft": T_dec * t / T_ver})
    print(f"T_decode {T_dec:.3f} s/token (points {', '.join(f'ctx {k}: {d['s_per_token']:.3f} s top1 {d['top1']}' for k, d in sorted(dec.items()))})")
    print(f"T_verify {T_ver:.3f} s/round (C={v['C']}, {v['L']} tokens, median block {T_blk:.3f} s, refresh sites "
          f"{v.get('refresh_sites')}, walls {[round(w, 2) for w in v['walls']]})")
    print(f"T_draft  {T_draft:.3f} s/round ({a.draft_layers} layers x the median verify block)")
    print(f"break-even tau {(T_ver + T_draft) / T_dec:.2f}")
    print("| benchmark | tau | speedup | (drafter free) |")
    print("|---|---|---|---|")
    for r in rows:
        print(f"| {r['bench']} | {r['tau']:.2f} | {r['speedup']:.2f}x | {r['speedup_free_draft']:.2f}x |")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"T_decode": T_dec, "decode": dec, "T_verify": T_ver, "verify": v, "T_draft": T_draft,
                       "rows": rows}, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
