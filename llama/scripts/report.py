"""Summarize fresh or archived first-block measurements using the Figure 9 protocol."""

import csv
import math
from statistics import median


CIRCUITS = ("streamed", "repacked", "self-fill")
STORAGE = {
    "streaming": ("query_tile_streaming", "dense", "streaming"),
    "shared-kv": ("shared_kv", "copied", "shared"),
    "qk-limbs": ("fewer_qk_input_limbs", "nine_limbs", "eight_limbs"),
}
CALLS = {
    "streaming": (3600, 3600), "shared-kv": (3600, 3600), "qk-limbs": (3600, 3600),
    "maximum": (3936, 2368), "qk": (3600, 3600), "circuits": (3600, 2368, 2032),
}
FIELDS = ("comparison", "trial", "arm", "seconds", "peak_mib", "vector_bootstraps",
          "relative_l2", "worst_head_relative_l2", "exact_softmax_relative_l2", "status")


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measurement(group, trial, arm, seconds, peak, calls, error, heads, exact, status):
    errors = [error, *heads, exact]
    if len(heads) != 32 or not all(math.isfinite(x) and x >= 0 for x in errors):
        raise ValueError(f"Invalid error data for {group} {trial} {arm}")
    worst = max(heads)
    if status != ("pass" if max(error, worst) <= 0.01 else "fail"):
        raise ValueError(f"Inconsistent 1% check for {group} {trial} {arm}")
    if not (0 < seconds < math.inf and peak > 0 and calls > 0):
        raise ValueError(f"Invalid measurement for {group} {trial} {arm}")
    return dict(zip(FIELDS, (group, trial, arm, seconds, peak, calls, error, worst, exact, status)))


def saved_measurements(preliminary, figure):
    if preliminary["setup"]["fixture_sha256"] != figure["fixture_sha256"]:
        raise ValueError("Different input fixtures")
    for group, (pair, left, right) in STORAGE.items():
        for role, name in zip(("control", "variant"), (left, right)):
            a = preliminary["pairs"][pair]["arms"][name]
            yield measurement(group, 0, role, a["seconds"], a["peak_mib"], a["vector_bootstraps"],
                              a["matched_relative_l2"], a["head_relative_l2"],
                              a["exact_softmax_relative_l2"], "pass")
    devices = {}
    for r in figure["measurements"]:
        group, trial = r["comparison"], r["trial"]
        if devices.setdefault((group, trial), r["device"]) != r["device"]:
            raise ValueError("Unpaired GPUs")
        heads = r["head_relative_l2"]
        weights = figure["reference_head_squared_norms"][r["reference"]]
        weighted = sum(w * e**2 for w, e in zip(weights, heads)) / sum(weights)
        if len(weights) != 32 or not math.isclose(math.sqrt(weighted), r["relative_l2"], rel_tol=1e-8):
            raise ValueError(f"Global and per-head errors disagree for {group} {trial}")
        yield measurement(group, trial, r["arm"], r["seconds"], r["peak_mib"], r["vector_bootstraps"],
                          r["relative_l2"], heads, r["exact_softmax_relative_l2"], r["status"])


def summarize(rows, out):
    groups = {}
    for row in rows:
        name, trial, arm = (row[k] for k in ("comparison", "trial", "arm"))
        block = groups.setdefault(name, {}).setdefault(trial, {})
        if arm in block:
            raise ValueError(f"Duplicate {name} {trial} {arm}")
        block[arm] = row

    stages, comparisons = [], []
    for name, blocks in groups.items():
        arms = CIRCUITS if name == "circuits" else ("control", "variant")
        for trial, block in blocks.items():
            if set(block) != set(arms):
                raise ValueError(f"Incomplete {name} trial {trial}")
            counts = tuple(block[a]["vector_bootstraps"] for a in arms)
            if name in CALLS and counts != CALLS[name]:
                raise ValueError(f"Unexpected bootstrap counts for {name} trial {trial}")
        passing = [key for key, b in blocks.items() if all(r["status"] == "pass" for r in b.values())]
        # Only the three-way experiment conditions the timing medians on all arms passing.
        keys = sorted(passing if name == "circuits" else blocks)
        if name == "circuits":
            print(f"All three circuits passed on {len(keys)}/{len(blocks)} keys: {keys}")
            if not keys:
                continue
        stats = []
        for arm in arms:
            selected = [blocks[k][arm] for k in keys]
            stats.append(dict(keys=" ".join(map(str, keys)),
                              seconds=median(r["seconds"] for r in selected),
                              peak_mib=median(r["peak_mib"] for r in selected),
                              vector_bootstraps=selected[0]["vector_bootstraps"],
                              max_global_pct=100 * max(r["relative_l2"] for r in selected),
                              max_head_pct=100 * max(r["worst_head_relative_l2"] for r in selected),
                              median_exact_pct=100 * median(r["exact_softmax_relative_l2"] for r in selected)))
        for left, right, a, b in zip(arms, arms[1:], stats, stats[1:]):
            comparisons.append(dict(comparison=name, control=left, variant=right, keys=a["keys"],
                                    passing=len(passing), total=len(blocks),
                                    control_s=a["seconds"], variant_s=b["seconds"],
                                    time_change_pct=100 * (b["seconds"] / a["seconds"] - 1),
                                    control_mib=a["peak_mib"], variant_mib=b["peak_mib"],
                                    peak_change_pct=100 * (b["peak_mib"] / a["peak_mib"] - 1),
                                    call_change=b["vector_bootstraps"] - a["vector_bootstraps"],
                                    control_max_head_pct=a["max_head_pct"], variant_max_head_pct=b["max_head_pct"]))
        if name == "streaming":
            stages.extend([dict(stage="Dense (12)", **stats[0]), dict(stage="Stream (12)", **stats[1])])
        elif name == "maximum":
            stages.append(dict(stage="Merge (18)", **stats[1]))
        elif name == "circuits":
            stages.extend([dict(stage="Repack (18)", **stats[1]), dict(stage="Self + swaps (12)", **stats[2])])

    if comparisons:
        write_csv(out / "comparisons.csv", comparisons)
    if len(stages) == 5:
        for i, row in enumerate(stages):
            previous = stages[i - 1] if i else row
            row.update(speedup_vs_dense=stages[0]["seconds"] / row["seconds"],
                       time_change_pct=100 * (row["seconds"] / previous["seconds"] - 1),
                       peak_change_pct=100 * (row["peak_mib"] / previous["peak_mib"] - 1),
                       call_change=row["vector_bootstraps"] - previous["vector_bootstraps"])
            print(f"{row['stage']:20s} {row['seconds']:6.2f} s  {row['peak_mib']:6,.0f} MiB  "
                  f"{row['vector_bootstraps']:,} bootstraps  {row['max_head_pct']:.3f}% worst head")
        write_csv(out / "stages.csv", stages)
    return stages, comparisons
