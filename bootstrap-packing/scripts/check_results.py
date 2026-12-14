#!/usr/bin/env python3
"""Print the report's bootstrap-packing numbers from the saved Slurm logs. Standard library only.

    python3 bootstrap-packing/scripts/check_results.py
"""
import re
import sys
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results"


def lines(name):
    return (RES / name).read_text().splitlines()


def gpu(name):
    return next((l.split(",")[0].replace("GPU 0: ", "").split(" (")[0] for l in lines(name)
                 if l.startswith(("NVIDIA", "GPU 0:"))), "?")


def summaries(name):
    out = []
    for l in lines(name):
        if "[prefill] SUMMARY" not in l:
            continue
        f = dict(re.findall(r"(\w+)=(\[[^\]]*\]|\S+)", l))
        out.append({"wall": float(f["wall"].rstrip("s")), "bts": int(f["bts"]), "top1": f["top1"],
                    "kl": float(f["medianKL"]) if f["medianKL"] != "nan" else None,
                    "free": float(f["free"].strip("[]").split(",")[0]) if f["free"].startswith("[") else None})
    return out


def routes():
    name = "routes_a100_31004944.log"
    print(f"Bootstrap routes, {gpu(name)} (eager ms per ciphertext)")
    seen = {}
    for l in lines(name):
        m = re.search(r"route (\w+) K=(\d+): eager ([\d.]+) /", l)
        if m:
            seen.setdefault((m[1], int(m[2])), float(m[3]))
    tables = {int(m[1]): float(m[2]) for l in lines(name)
              for m in [re.search(r"slots (\d+) drops \[1, 2, 3, 4, 5, 6, 7, 8\]: tables total k1 \d+ B \(([\d.]+) GB\)", l)] if m}
    for r in ("dense", "512", "1024", "2048"):
        t = f"{tables[int(r)]:.1f} GB" if r.isdigit() else ""
        print(f"  {r:>6}: one {seen[(r, 1)]:7.2f}, batch of 8 {seen[(r, 8)]:7.2f}  {t}")
    saved = 2 * seen[("512", 8)] - seen[("1024", 8)]
    print(f"  one pack saves {2 * seen[('512', 1)] - seen[('1024', 1)]:.1f} ms alone, {saved:.1f} ms batched")


def row(label, s):
    free = f"{s['free']:.2f} GB free" if s["free"] is not None else ""
    print(f"  {label:<34}{s['bts']:>5} bts  top-1 {s['top1']:>7}  KL {s['kl']:.3g}  {s['wall']:6.2f} s  {free}")


def capture():
    name = "capture_e2e_a100_31005314.log"
    print(f"\nPacking before placement ({gpu(name)})")
    s = summaries(name)
    row("CPU capture, unpacked", s[0])
    row("CPU capture, packed", s[1])
    row("planned GPU, unpacked", s[2])
    row("planned GPU, packed", s[3])
    return s[1]["bts"] < s[0]["bts"] and s[3]["bts"] > s[2]["bts"]


def planned():
    name = "planned_base_vs_24packs_rtx6000_31213839.log"
    print(f"\nPacking after placement ({gpu(name)}, CUDA graphs, median of three)")
    base, pk24 = summaries(name)
    pk49 = summaries("planned_49packs_rtx6000_31214833.log")[0]
    row("baseline", base)
    row("greedy pairing, 24 packs", pk24)
    row("exact pairing, 49 packs", pk49)
    eager = summaries("planned_base_rtx6000_31094075.log")[0]
    defer = summaries("planned_defer_only_rtx6000_31102630.log")[0]
    print(f"  without graphs: baseline {eager['wall']:.2f} s, same operations in packed order {defer['wall']:.2f} s")
    return (base["bts"], pk24["bts"], pk49["bts"]) == (576, 552, 527) and all(
        s["top1"] == "127/128" for s in (base, pk24, pk49))


if __name__ == "__main__":
    routes()
    ok = capture()
    ok &= planned()
    print("\nall checks pass:", ok)
    sys.exit(0 if ok else 1)
