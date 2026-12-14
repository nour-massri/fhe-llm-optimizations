"""Reconcile phase samples with simultaneous native allocation requests."""
import argparse
from collections import Counter
import csv
from datetime import datetime
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

API = {
    "cudaMalloc": "device",
    "cudaMallocAsync": "device_async_requested",
    "cudaMallocFromPoolAsync": "device_async_requested",
    "cudaMallocManaged": "managed_logical",
    "cudaMallocHost": "host_pinned",
    "cudaHostAlloc": "host_pinned",
}

def owner(stack, size, register_file_size):
    if "Program::make_cerium_functions" in stack:
        if size == register_file_size:
            return "virtual_register_pool"
        if "EvaluatorContext::" in stack:
            return "evaluator_tables"
        # The native constructor creates these three extents per conversion unit.
        if "DevicePointer" in stack and size in (48 * 65536 * 4, 64 * 65536 * 4, 64 * 4):
            return "basis_conversion_workspace"
    if "DeviceBaseConverter::" in stack:
        return "basis_conversion_metadata"
    if "get_pointer_from_term" in stack:
        return "graph_and_program_buffer"
    if "Evaluator::" in stack or "EvaluatorContext::" in stack:
        return "kernel_arguments_and_tables"
    for keys, category in (
        (("copy_remapable_inputs", "RemapableInputs"), "encoded_weight_backing"),
        (("allocate_virtual_registers", "allocate_vregs", "VirtualRegister"), "virtual_register_pool"),
        (("copy_ciphertext_inputs",), "ciphertext_upload"),
        (("get_program_outputs",), "ciphertext_output"),
        (("copy_inputs_to_device", "copy_immutable_inputs"), "input_pools_keys_constants_and_ciphertexts"),
    ):
        if any(key in stack for key in keys):
            return category
    return "unattributed"

def summarize(samples_path, stage_path, ledger_path, symbols_path=None, sample_zone='UTC', vregs=16384):
    stages = json.loads(stage_path.read_text())["stages"]
    boundaries = stages[0]["boundaries"]
    with samples_path.open() as handle:
        samples = [(int(datetime.strptime(stamp.strip(), "%Y/%m/%d %H:%M:%S.%f")
                        .replace(tzinfo=ZoneInfo(sample_zone)).timestamp()*1e9), int(used.strip()))
                   for stamp, used in csv.reader(handle)]
    events = []
    if ledger_path is not None:
        resolved = {}
        if symbols_path is not None:
            with symbols_path.open() as symbols:
                for line in symbols:
                    address, name = line.rstrip("\n").split("\t", 1)
                    resolved[address.removeprefix("0x")] = name
        for line in ledger_path.read_text().splitlines():
            ns, api, pointer, size, success, *stack = line.split("\t")
            frames = []
            for frame in stack:
                match = re.search(r"libCeriumRuntime\.so@([0-9a-f]+):", frame)
                frames.append(resolved.get(match.group(1), frame) if match else frame)
            events.append((int(ns), api, pointer, int(size), int(success), "\t".join(frames)))
        events.sort()
    snapshots = []
    live = {}
    unknown_frees = 0
    overwritten_live_pointers = 0
    failed = Counter()
    cursor = 0
    for first, last in zip(boundaries, boundaries[1:]):
        start = first["realtime_ns"]
        stop = last["realtime_ns"]
        within = [(t, used) for t, used in samples if start <= t < stop]
        if not within:
            continue
        timestamp, used = max(within, key=lambda pair: pair[1])
        matching_monotonic = first["monotonic_ns"] + timestamp - start
        while cursor < len(events) and events[cursor][0] <= matching_monotonic:
            _, api, pointer, size, result, stack = events[cursor]
            cursor += 1
            if result:
                failed[api] += 1
                continue
            if pointer in ("(nil)", "0x0"):
                continue
            if api in API:
                overwritten_live_pointers += pointer in live
                live[pointer] = API[api], owner(stack, size, vregs * 65536 * 4), size
            elif pointer in live:
                del live[pointer]
            else:
                unknown_frees += 1
        usage = {}
        for kind, semantic, size in live.values():
            usage.setdefault(kind, Counter())[semantic] += size
        snapshots.append({"phase": last["phase_end"], "elapsed_seconds":
                          (last["monotonic_ns"]-first["monotonic_ns"])/1e9,
                          "sample_count": len(within), "peak_device_mib": used,
                          "peak_realtime_ns": timestamp,
                          "host_rss_at_phase_end": last["host_rss"],
                          "host_hwm_kib_at_phase_end": last["host_high_water_kib"],
                          "simultaneous_api_requested_bytes_by_kind_and_owner": usage})
    return {"phase_sample_peaks": snapshots, "allocation_event_count": len(events),
            "observed_api_counts": Counter(event[1] for event in events),
            "untracked_free_requests_through_peak_queries": unknown_frees,
            "live_pointer_overwrites_through_peak_queries": overwritten_live_pointers,
            "failed_requests_through_peak_queries": failed,
            "earliest_sample_device_mib": samples[0][1],
            "method_limits": [
                "Same-timestamp lookup of pending/requested backing allocations",
                "Managed requirements and async request sizes do not imply physical residency",
                "Driver-only allocations and CUDA pool reserve bytes may be absent",
                "Native logical slices inside working buffers do not appear as allocations",
                "Host RSS and HWM refer to phase ends and cannot be added to sample-time GPU usage",
            ]}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=Path, required=True)
    parser.add_argument("--ledger", type=Path)
    parser.add_argument("--symbols", type=Path)
    parser.add_argument("--sample-zone", default="UTC")
    parser.add_argument("--vregs", type=int, default=16384)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.case/"memory.csv", args.case/"stages-repeat-0.json", args.ledger, args.symbols, args.sample_zone, args.vregs)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
