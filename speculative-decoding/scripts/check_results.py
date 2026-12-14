#!/usr/bin/env python3
"""Print the report's speculative-decoding numbers from the saved results. Standard library only.

    python3 speculative-decoding/scripts/check_results.py
"""
import json
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def load(name):
    p = RES / name
    return json.loads(p.read_text()) if p.exists() else None


def block_sweep():
    d = load("block_sweep.json")
    sets = d["datasets"]
    blocks = [b["block_size"] for b in next(iter(sets.values()))["blocks"]]
    print(f"Tokens per round, greedy, {d['max_new_tokens']} new tokens, drafter trained at block {d['trained_block']}")
    print(f"{'dataset':<11}" + "".join(f"{'block ' + str(b):>10}" for b in blocks) + f"{'prompts':>9}")
    ok = True
    for name, s in sets.items():
        tpr = {b["block_size"]: b["tokens_per_round"] for b in s["blocks"]}
        best = max(tpr, key=tpr.get)
        ok &= best == 12
        print(f"{name:<11}" + "".join(f"{tpr[b]:>10.2f}" for b in blocks) + f"{s['samples']:>9}")
    print("block 12 best on every dataset:", ok)
    for name, s in sets.items():
        b16 = next(b for b in s["blocks"] if b["block_size"] == 16)
        over12 = sum(b16["histogram"][13:])
        print(f"  {name}: block 16 full-block rate {b16['full_block_rate']:.3f}, "
              f"rounds committing more than 12 tokens {100 * over12:.1f}%, same output as block 10 "
              f"{100 * b16['same_output']:.0f}%")
    return ok


def verify_rounds():
    print("\nEncrypted verify pass (16 positions, client picks tokens), RTX PRO 6000")
    for f in sorted(RES.glob("verify_*.json")):
        v = load(f.name)
        print(f"  {f.stem}: {Path(v['window']).stem} round {v['round']}, {v['C']} cached tokens, {v['wall']:.2f} s, "
              f"drafts accepted {v['acc']} (simulator {v['acc_twin']}, plaintext {v['acc_plain']}), "
              f"top-1 vs simulator {v['top1_vs_twin']}/16, refreshes {v['refresh_sites']}")
    dec = load("speedup.json")["decode"]["52"]
    print(f"  decode baseline, 52-token context: {dec['s_per_token']:.2f} s/token, top-1 {dec['top1']}")
    st = load("stage_times.json")["decode_baseline"]
    print(f"  decode baseline, stage-timed rerun: {st['s_per_token']:.3f} s/token ({st['note'].split(';')[0]})")
    return dec["s_per_token"]


def decode_log(name):
    lines = (RES / name).read_text().splitlines()
    gpu = next(l.split("gpu=")[1].split(",")[0] for l in lines if "gpu=" in l)
    summary = next(l for l in lines if "SUMMARY" in l)
    fields = dict(f.split("=", 1) for f in summary.split()[2:] if "=" in f)
    tokens = [int(l.split("top1=")[1].split()[0]) for l in lines if l.startswith("[llama] pos")]
    return gpu, float(fields["steady_median_s"]), fields["top1"], tokens


def drafter_approximations():
    print("\nDrafter tokens per round at block 10, prompts capped at 128 tokens, 384 new tokens")
    m = load("drafter_approximations.json")
    n = load("drafter_noise.json")
    sites = m["mirror_sites"]["m_llama"]
    print(f"  approximated sites: {len(sites)}, inputs outside the fitted range "
          f"{sum(v[0] for v in sites.values())}, non-finite {sum(v[2] for v in sites.values())}")
    cols = [("exact", m, "s0"), ("Llama approx", m, "m_llama"), ("wide approx", m, "m_wide")]
    cols += [(f"noise {s}", n, f"s{s}") for s in ("0.001", "0.01", "0.03", "0.1")]
    print(f"  {'dataset':<11}" + "".join(f"{c[0]:>14}" for c in cols))
    same, drop = True, 0.0
    for ds in m["datasets"]:
        taus = [d["datasets"][ds]["tau"][f"b10_v128256_{k}_m10"] for _, d, k in cols]
        same &= all(abs(t - taus[0]) < 0.01 for t in taus[1:3])
        drop = max(drop, n["datasets"][ds]["tau"]["b10_v128256_s0_m10"] - taus[-1])
        print(f"  {ds:<11}" + "".join(f"{t:>14.2f}" for t in taus))
    print(f"  approximations change tokens per round by less than 0.01: {same}; largest drop at 10% noise {drop:.3f}")
    return same


def round_h200(t_decode):
    d = load("round_h200.json")
    if d is None:
        print("\nround_h200.json not saved yet")
        return
    print("\nNon-interactive rounds on an H200")
    total, toks = 0.0, 0
    for r in d["rounds"]:
        print(f"  round {r['round']}: tokens {r['tokens']}, {r['round_s']:.2f} s")
        total += r["round_s"]
        toks += len(r["tokens"])
    print(f"  {toks} tokens in {total:.2f} s: {total / toks:.2f} s/token, match greedy {d.get('match')}")
    last = d["rounds"][-1]
    labels = d["labels"][len(d["labels"]) - len(last["stage_s"]):]
    groups = {}
    for lab, s in zip(labels, last["stage_s"].values()):
        if lab[0] == "v" and lab[1:].isdigit():
            key = "target, 32 layers"
        elif lab[0] == "d" and lab[1:].isdigit():
            key = "drafter, 5 layers"
        elif lab.startswith("d.ctx"):
            key = "d.ctx"
        else:
            key = lab
        groups[key] = groups.get(key, 0.0) + s
    for k, s in groups.items():
        print(f"    {k:<20}{s:7.2f} s  {100 * s / last['round_s']:5.1f}%")
    print(f"  setup {d['setup_s']:.1f} s, compile {d['compile_s']:.1f} s")
    gpu, t_h200, top1, base = decode_log("decode_h200_32992881.log")
    toks = [t for r in d["rounds"] for t in r["tokens"]]
    print(f"  token-by-token decode on the same {gpu}: {t_h200:.2f} s/token, top-1 {top1}, "
          f"first tokens {base[:5]}, round tokens are its prefix: {base[:len(toks)] == toks}")
    for name, t in ((gpu, t_h200), ("RTX PRO 6000", t_decode)):
        print(f"  break-even tokens per round vs {t:.2f} s/token ({name}): {last['round_s'] / t:.1f}")
    return base[:len(toks)] == toks


if __name__ == "__main__":
    ok = block_sweep()
    t = verify_rounds()
    ok &= drafter_approximations()
    ok &= round_h200(t) is not False
    sys.exit(0 if ok else 1)
