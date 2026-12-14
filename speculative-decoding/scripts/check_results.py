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
    print(f"  break-even tokens per round vs {t_decode:.2f} s/token: {last['round_s'] / t_decode:.1f}")
    print(f"  setup {d['setup_s']:.1f} s, compile {d['compile_s']:.1f} s")


if __name__ == "__main__":
    ok = block_sweep()
    t = verify_rounds()
    round_h200(t)
    sys.exit(0 if ok else 1)
