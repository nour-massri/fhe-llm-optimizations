"""Evaluate every transformer block while transporting only ciphertexts between stages."""

import ctypes
import gc
import resource
from pathlib import Path
import json
import os
import time

from full_runtime import ModelCache, prepare_program
from memory_probe import snapshot, force_weight_eviction, set_stage


def run(runtime, context, root, stage, compiled, entry, names, raw, aliases,
        initial_ciphertexts, masks, layers, chunk_layers, tiles, audit_path, share_immutable=False,
        profile_directory=None):
    if layers % chunk_layers:
        raise ValueError("The encrypted block count must divide into complete stages")
    cudart = ctypes.CDLL("libcudart.so")

    def synchronize():
        error = cudart.cudaDeviceSynchronize()
        if error:
            raise RuntimeError(f"CUDA synchronization failed: {error}")

    def phase(record, name):
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        record.append({"phase_end": name, "monotonic_ns": time.monotonic_ns(),
                       "realtime_ns": time.time_ns(),
                       "host_rss": status["VmRSS"].strip(),
                       "host_locked": status["VmLck"].strip(),
                       "host_high_water_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})

    incoming = initial_ciphertexts
    records = []
    started = time.perf_counter()
    for first in range(0, layers, chunk_layers):
        set_stage(first)
        boundaries = []
        phase(boundaries, "idle")
        snapshot("before_weights")
        stage_started = time.perf_counter()
        cache = ModelCache(runtime, context, root, stage, chunk_layers,
                           rest=tiles > 1, start_layer=first)
        cache.offload()
        phase(boundaries, "weight_staging")
        snapshot("weights_offloaded")
        loaded = time.perf_counter()
        if share_immutable:
            from immutable_inputs import prepare
            # Each stage starts from the original input layout; the sharing
            # planner writes a smaller private copy for that stage's program.
            for name in names:
                original = compiled / name / "inputs0.original"
                if original.exists():
                    (compiled / name / "inputs0").write_bytes(original.read_bytes())
            program, functions = prepare(runtime, context, compiled, entry, names, raw, cache, aliases)
        else:
            program, functions = prepare_program(runtime, context, compiled, entry, names, raw, cache, aliases)
        phase(boundaries, "preparation")
        snapshot("prepared")
        prepared = time.perf_counter()
        functions[entry].copy_ciphertext_inputs_to_gpu(str(compiled / entry / "inputs"), 1, incoming)
        for name, ciphertexts in masks.items():
            functions[name].copy_ciphertext_inputs_to_gpu(str(compiled / name / "inputs"), 1, ciphertexts)
        synchronize()
        phase(boundaries, "input_transfer")
        snapshot("inputs_uploaded")
        compute_started = time.perf_counter()
        profiling = profile_directory is not None
        if profiling:
            import torch
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as profiler:
                with torch.profiler.record_function(entry):
                    program.run()
                    synchronize()
        else:
            program.run()
            synchronize()
        compute_seconds = time.perf_counter() - compute_started
        phase(boundaries, "compute")
        snapshot("compute_complete")
        outgoing = functions[entry].get_program_outputs()
        synchronize()
        phase(boundaries, "output_transfer")
        snapshot("outputs_read")
        # Only after computing and exporting the original outputs: controlled
        # eviction measures resident public-weight pages, never logical capacity.
        if os.environ.get("CERIUM_ALLOCATION_LEDGER"):
            for holder_name, holder in cache.holders.items():
                holder.offload_remapables_to_host()
                snapshot("offload:" + holder_name)
            del holder
            snapshot("all_weights_offloaded")
            force_weight_eviction()
        if profiling:
            from runtime_helpers import export_profile
            import gzip, shutil
            destination = profile_directory / f"blocks-{first:02d}-{first+chunk_layers-1:02d}"
            destination.mkdir()
            export_profile(profiler, destination)
            trace = destination / "cuda-trace.json"
            with trace.open("rb") as source, gzip.open(trace.with_suffix(".json.gz"), "wb", compresslevel=1) as target:
                shutil.copyfileobj(source, target)
            trace.unlink()
            del profiler
            gc.collect()
        # These objects contain RNS ciphertext polynomials, with no decoding,
        # decryption, fresh encryption, or change of cryptographic scale.
        incoming = {f"X{tile}_{i}": outgoing[f"out{tile}_{i}"]
                    for tile in range(tiles) for i in range(16)}
        incoming.update({name: value for name, value in initial_ciphertexts.items()
                         if name.startswith("att_mask")})
        record = {"first_block": first, "blocks": chunk_layers,
                  "public_weight_load_seconds": loaded - stage_started,
                  "program_prepare_seconds": prepared - loaded,
                  "encrypted_compute_seconds": compute_seconds,
                  "stage_seconds_before_teardown": time.perf_counter() - stage_started,
                  "interstage_transport": "RNS ciphertext objects, D2H then H2D; no decryption"}
        record["immutable_inputs"] = "shared logical descriptors" if share_immutable else "native per-function storage"
        record["profiled_compute"] = profiling
        del functions, program
        gc.collect()
        snapshot("program_deleted")
        del cache
        gc.collect()
        synchronize()
        record["stage_seconds_including_teardown"] = time.perf_counter() - stage_started
        phase(boundaries, "teardown")
        snapshot("cache_deleted")
        record["boundaries"] = boundaries
        records.append(record)
        audit_path.write_text(json.dumps({"layers": layers, "chunk_layers": chunk_layers,
            "completed_blocks": first + chunk_layers, "client_decryptions_inside_stack": 0,
            "stages": records}, indent=2) + "\n")
        print(json.dumps(record), flush=True)
    return outgoing, {"server_pipeline_seconds": time.perf_counter() - started,
                      "encrypted_compute_seconds": sum(item["encrypted_compute_seconds"] for item in records),
                      "public_weight_load_seconds": sum(item["public_weight_load_seconds"] for item in records),
                      "stages": records, "client_decryptions_inside_stack": 0}
