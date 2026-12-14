"""Attribute softmax phases in every actual stage from graph and kernel anchors."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
import trace
case = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "evidence"
validate_prefix = "--validate-prefix" in sys.argv[3:]
compiled = case / "compiled/softmax_128x128_vec/functions0"
blocks = re.split(r"(?m)^function\d+\s*\{", compiled.read_text())[1:]
call_ids = [int(re.search(r"\.id:\s*(\d+)", block)[1]) for block in blocks
            if ".function_name: bootstrap_32K_35lvl_t1_vec" in block]
assert call_ids[:10] == [1,1049,2058,3058,4097,5114,6118,7128,7331,7576] and len(call_ids) == 16
phases = [
    ("Pack initial scores", [0], [], 0),
    ("Refresh initial scores", [], [1], 1),
    ("Row-maximum tree", list(range(2,16,2)), list(range(3,16,2)), 7),
    ("Finish row max; shift scores and begin exponential", [16], [17], 1),
    ("Finish exponential; causal mask and denominator reduction", [18], [19], 1),
    ("Reciprocal and output normalization", list(range(20,31,2)), list(range(21,31,2)), 6),
]
breakdown = defaultdict(lambda: [0,0,0.0,0.0])
for first in range(0,32,4):
    path = case / f"blocks-{first:02d}-{first+3:02d}/cuda-trace.json.gz"
    if validate_prefix and not path.exists():
        break
    graphs = defaultdict(list)
    owners = defaultdict(set)
    for event in trace.events(path):
        if event.get("cat") != "kernel":
            continue
        name = event["name"]
        ns = "softmax" if "Cerium::softmax_128x128_vec::" in name else "boot" if "Cerium::bootstrap_32K_35lvl_t1_vec::" in name else None
        if ns is None:
            continue
        corr = event["args"].get("correlation")
        owners[corr].add(ns)
        graphs[corr].append((event["ts"],event["dur"],event["tid"],ns,name))
    selected = [sorted(graphs[corr]) for corr, n in owners.items() if "softmax" in n]
    assert len(selected) == 32
    for graph in selected:
        groups = []
        for item in graph:
            if not groups or groups[-1][-1][3] != item[3]:
                groups.append([])
            groups[-1].append(item)
        assert len(groups) == 31
        assert [len(groups[i]) for i in range(1,20,2)] == [497]*10
        assert [len(groups[i]) for i in range(0,20,2)] == [1,696,643,626,686,653,635,642,213,267]
        for ordinal, call in enumerate(call_ids[:10]):
            assert f"::_kernel_{call-1}(" in groups[2*ordinal][-1][4]
            assert f"::_kernel_{call+1}(" in groups[2*ordinal+2][0][4]
        for label, own, boot, _ in phases:
            for indices, kind in ((own,0),(boot,1)):
                for i in indices:
                    breakdown[label][kind] += len(groups[i])
                    breakdown[label][kind+2] += sum(item[1] for item in groups[i])/1e6
    print(f"Validated softmax graph anchors: blocks {first}–{first+3}", flush=True)

if validate_prefix:
    print("Available-prefix validation only; no whole-model softmax data written.")
    sys.exit(0)
rows = []
for label, _, _, refreshes in phases:
    own_count, boot_count, own, boot = breakdown[label]
    assert boot_count == refreshes*256*497
    rows.append({"phase": label, "observed_replays":256, "bootstrap_calls":refreshes*256,
                 "self_events":own_count, "bootstrap_events":boot_count,
                 "self_gpu_seconds":own, "bootstrap_gpu_seconds":boot,
                 "inclusive_gpu_seconds":own+boot})
with (out / "operator-all32.csv").open() as handle:
    total = next(float(row["inclusive_gpu_seconds"]) for row in csv.DictReader(handle)
                 if row["namespace"] == "softmax_128x128_vec")
assert abs(sum(row["inclusive_gpu_seconds"] for row in rows)-total) < 1e-6
with (out / "softmax-phases-all32.csv").open("w") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
