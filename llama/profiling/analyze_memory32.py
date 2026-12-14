"""Reconcile all 32 blocks using observed, coexisting native allocations.

Run after completion; staged destruction attributes managed-weight backing, not
the exact residency of weight payload pages. Never sum memory over stages.
"""
from bisect import bisect_left
from collections import Counter
from functools import lru_cache
from pathlib import Path
import csv
import gzip
import json
import re
import sys

HERE = Path(__file__).resolve().parent
from analyze_allocations import API, owner

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "evidence"
job = sys.argv[2]
snapshots = sorted((json.loads(line) for line in
                   (folder / f"full32-{job}.probes.jsonl").read_text().splitlines()),
                   key=lambda row: row["monotonic_ns"])
assert {row["first_block"] for row in snapshots} == set(range(0, 32, 4))
times = [row["monotonic_ns"] for row in snapshots]
symbols = {}
for line in (folder / f"full32-{job}.symbols.tsv").read_text().splitlines():
    address, name = line.split("\t", 1)
    symbols[address.removeprefix("0x")] = name

@lru_cache(maxsize=32768)
def category(stack, size):
    frames = []
    for frame in stack.split("\t"):
        match = re.search(r"libCeriumRuntime\.so@([0-9a-f]+):", frame)
        frames.append(symbols.get(match[1], frame) if match else frame)
    return owner("\t".join(frames), size, 16384 * 65536 * 4)

live = {}
cursor = 0
audit = Counter()
api_counts = Counter()
last_ns = 0
minimum_boundary_distance = float("inf")
maximum_inversion = 0

def capture(snapshot):
    kinds = {}
    counts = Counter()
    for kind, semantic, size in live.values():
        kinds.setdefault(kind, Counter())[semantic] += size
        counts[kind] += 1
    ordinary = sum(kinds.get("device", {}).values())
    snapshot.update(ordinary_requested=ordinary,
                    cuda_gap=snapshot["cuda_used"] - ordinary,
                    live_requests=kinds, live_counts=counts)

with gzip.open(folder / f"full32-{job}.tsv.gz", "rt") as handle:
    for line in handle:
        ns, api, pointer, size, status, stack = line.rstrip().split("\t", 5)
        ns, size, status = int(ns), int(size), int(status)
        maximum_inversion = max(maximum_inversion, last_ns - ns)
        last_ns = max(ns, last_ns)
        i = bisect_left(times, ns)
        for t in times[max(0, i-1):i+1]:
            minimum_boundary_distance = min(minimum_boundary_distance, abs(t-ns))
        while cursor < len(snapshots) and times[cursor] < ns:
            capture(snapshots[cursor])
            cursor += 1
        api_counts[api] += 1
        if status:
            audit["failed_requests"] += 1
            continue
        if pointer in ("(nil)", "0x0"):
            continue
        if api in API:
            audit["live_pointer_overwrites"] += pointer in live
            live[pointer] = API[api], category(stack, size), size
        elif api.startswith("cudaFree"):
            audit["untracked_frees"] += pointer not in live
            live.pop(pointer, None)
        else:
            raise ValueError(api)
while cursor < len(snapshots):
    capture(snapshots[cursor])
    cursor += 1

# Records may reach the ledger out of order from concurrent threads. Verify no
# observed inversion can cross a quiescent checkpoint before using stream order.
assert minimum_boundary_distance > maximum_inversion, (minimum_boundary_distance, maximum_inversion)
assert not audit["live_pointer_overwrites"] and not audit["untracked_frees"], audit
assert not api_counts["cudaMallocAsync"] and not api_counts["cudaMallocFromPoolAsync"]
stages = []
for first in range(0, 32, 4):
    rows = {row["label"]: row for row in snapshots if row["first_block"] == first}
    compute, deleted, freed = (rows[key] for key in ("compute_complete", "program_deleted", "cache_deleted"))
    assert compute["ordinary_requested"] > 0
    assert deleted["ordinary_requested"] == freed["ordinary_requested"] == 0
    assert sum(deleted["live_requests"]["managed_logical"].values()) > 0
    assert sum(freed["live_counts"].values()) == 0
    weights = deleted["cuda_used"] - freed["cuda_used"]
    overhead = compute["cuda_gap"] - weights
    assert weights >= 0 and overhead >= 0
    stages.append({"first_block": first, "last_block": first+3,
                   "cuda_allocatable_bytes": compute["cuda_total"],
                   "compute_cuda_used_bytes": compute["cuda_used"],
                   "ordinary_requested_bytes": compute["ordinary_requested"],
                   "managed_weight_gpu_backing_bytes": weights,
                   "cuda_execution_overhead_bytes": overhead,
                   "cuda_overhead_released_with_program_bytes": compute["cuda_gap"]-deleted["cuda_used"],
                   "cuda_overhead_retained_after_native_deallocation_bytes": freed["cuda_used"],
                   "managed_weight_capacity_bytes": sum(deleted["live_requests"]["managed_logical"].values()),
                   "compute_checkpoint_monotonic_ns": compute["monotonic_ns"],
                   "compute_live_requests": compute["live_requests"]})
    assert stages[-1]["ordinary_requested_bytes"] + weights + overhead == compute["cuda_used"]
peak = max(stages, key=lambda row: row["compute_cuda_used_bytes"])
result = {"job": job, "observed_blocks": 32, "observed_stage_count": len(stages),
          "peak_compute_checkpoint": peak, "stages": stages,
          "audit": dict(audit), "observed_api_counts": dict(api_counts),
          "maximum_timestamp_inversion_ns": maximum_inversion,
          "minimum_event_to_checkpoint_distance_ns": minimum_boundary_distance,
          "method": "Ordinary live requests at each synchronized checkpoint; managed-weight backing from subsequent controlled destruction within the same stage. Not exact per-page payload residency; not a sum of stage peaks."}
(folder / "memory32-summary.json").write_text(json.dumps(result, indent=2)+"\n")
(folder / "memory32-checkpoints.json").write_text(json.dumps(snapshots, indent=2)+"\n")
with (folder / "memory32-stages.csv").open("w") as handle:
    columns = [key for key in stages[0] if key != "compute_live_requests"]
    writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
    writer.writeheader(); writer.writerows(stages)
print(json.dumps(result, indent=2))
