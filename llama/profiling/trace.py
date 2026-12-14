"""Audit overlap and CUPTI correlations in the preserved Chrome trace."""
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re

def events(path):
    with gzip.open(path, "rt") as source:
        for line in source:
            if line.strip() == '"traceEvents": [':
                break
        buffer = []
        for line in source:
            if line.startswith("  ]"):
                break
            buffer.append(line)
            if line in ("  },\n", "  }\n"):
                yield json.loads("".join(buffer).rstrip().rstrip(","))
                buffer = []

def union(intervals):
    total, stop = 0.0, float("-inf")
    for first, last in sorted(intervals):
        total += max(0, last - max(first, stop))
        stop = max(stop, last)
    return total / 1e6


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Summarize concurrent CUDA events and namespace timings")
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    spans = []
    families = Counter()
    bootstrap = []
    for event in events(args.trace):
        if event.get("ph") != "X" or event.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset"):
            continue
        start = event["ts"]
        duration = event["dur"]
        interval = (start, start + duration)
        match = re.search(r"Cerium::([^:]+)::", event["name"])
        namespace = match[1] if match else event["cat"]
        families[namespace] += duration / 1e6
        spans.append(interval)
        if "bootstrap" in namespace:
            bootstrap.append(interval)
    print(json.dumps({"event_sum_seconds": sum(families.values()), "device_union_seconds": union(spans),
                      "bootstrap_union_seconds": union(bootstrap), "by_namespace_seconds": families}, indent=2))
