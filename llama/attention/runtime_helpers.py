"""Shared measurement support for the tiled Cerium and full-model runners."""

import ctypes
from datetime import datetime
from hashlib import file_digest
import json
import os
from pathlib import Path
import random
import shutil
import socket
import subprocess
import sys
import time
import uuid

import numpy as np


def runtime_environment():
    return {name: os.environ.get(name) for name in (
        "CERIUM_RUNTIME_USE_UVM_EVERYTHING", "CERIUM_RUNTIME_NUM_ITERS",
        "CERIUM_RUNTIME_ALL_OPS_IN_STREAM", "CERIUM_RUNTIME_REMAPABLES_USE_EXPLICIT_COPY",
        "CERIUM_RUNTIME_PERFORM_UVM_PREFETCHING")}


def export_profile(profiler, output):
    import torch
    profiler.export_chrome_trace(str(output / "cuda-trace.json"))
    kernels = {}
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            kernels[event.name] = kernels.get(event.name, 0.0) + event.device_time_total
    if not kernels:
        raise RuntimeError("Profiler recorded no CUDA device events")
    (output / "cuda-kernels-us.json").write_text(json.dumps(kernels, indent=2) + "\n")


def gpu_uuid():
    driver = ctypes.CDLL("libcuda.so.1")
    device = ctypes.c_int()
    identifier = (ctypes.c_ubyte * 16)()
    for result in [driver.cuInit(0), driver.cuDeviceGet(ctypes.byref(device), 0),
                   driver.cuDeviceGetUuid_v2(ctypes.byref(identifier), device)]:
        if result:
            raise RuntimeError(f"CUDA device lookup failed: {result}")
    return "GPU-" + str(uuid.UUID(bytes=bytes(identifier)))


def execute(root, compiled, entry, names, raw, output, trial, repeats, output_scale, profile=False,
            input_overrides=None, share_immutable=False, warmups=1, *,
            compact_metadata=None, aliases=None, save_inputs=None, replay_inputs=None):
    sys.path.insert(0, str(root / "benchmarks/llama"))
    import llama_runner as native
    import cerium.runtime as runtime

    output.mkdir(parents=True, exist_ok=False)
    identifier = gpu_uuid()
    gpu = subprocess.check_output([
        "nvidia-smi", "-i", identifier,
        "--query-gpu=name,uuid,driver_version", "--format=csv,noheader",
    ], text=True).strip()
    device_total_mib = int(subprocess.check_output(["nvidia-smi", "-i", identifier,
        "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).strip())
    (output / "hardware.json").write_text(json.dumps({"gpu": gpu,
        "device_total_mib": device_total_mib, "host": socket.gethostname(),
        "runtime_environment": runtime_environment()}, indent=2) + "\n")
    memory_file = (output / "memory.csv").open("w")
    sampler = subprocess.Popen([
        "nvidia-smi", "-i", identifier, "--query-gpu=timestamp,memory.used",
        "--format=csv,noheader,nounits", "-lms", "20",
    ], stdout=memory_file)
    phase_start = phase_end = None
    boundaries = []

    def mark(name):
        status = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines())
        boundaries.append({"phase_end": name, "monotonic_ns": time.monotonic_ns(),
                           "realtime_ns": time.time_ns(), "host_rss": status["VmRSS"].strip(),
                           "host_high_water_kib": int(status["VmHWM"].split()[0])})

    mark("idle")
    setup_start = time.perf_counter()
    try:
        native.configureBootstrapLVL(52)
        context = runtime.Context(32768, native.Primes)
        random.seed(20261207 + trial)
        seed = np.random.default_rng(20261207 + trial).integers(0, 2**32, size=8).tolist()
        encryption_context = runtime.CKKSEncryptorContext(
            context, native.generate_secret_key(32768, 32768),
            native.generate_secret_key(32768, 32), seed,
        )
        encryptor = runtime.CKKSEncryptor(encryption_context, seed)
        generator = runtime.IOGenerator(context)
        from scalar_control import freeze
        scalar_control = freeze(raw, compiled, names)
        (output / "scalar-control.json").write_text(json.dumps(scalar_control, indent=2) + "\n")
        inputs = runtime.RawInputsWrapper(raw)
        snapshots = {}
        if save_inputs or replay_inputs:
            from preliminary import input_contract
            contract = json.dumps({name: input_contract(compiled / name / "program_inputs")
                                   for name in names}, sort_keys=True)
            if save_inputs:
                save_inputs.mkdir()
                (save_inputs / "input-contract.json").write_text(contract)
            elif (replay_inputs / "input-contract.json").read_text() != contract:
                raise ValueError("Compiled schedules have different serialized input contracts")
        for name in names:
            directory = compiled / name
            metadata = directory / "program_inputs"
            key_file, plaintext_file = (directory / item for item in ("evalkeys", "plaintexts"))
            if replay_inputs:
                for file in (key_file, plaintext_file):
                    source = replay_inputs / f"{name}.{file.name}"
                    file.symlink_to(source)
            else:
                generator.generate_and_serialize_evalkeys(str(key_file), str(metadata), encryption_context)
                generator.generate_and_serialize_plaintexts(str(plaintext_file), str(metadata), inputs)
                if save_inputs:
                    for file in (key_file, plaintext_file):
                        stored = save_inputs / f"{name}.{file.name}"
                        shutil.move(file, stored)
                        file.symlink_to(stored)
        if save_inputs or replay_inputs:
            for name in names:
                for item in ("evalkeys", "plaintexts"):
                    path = compiled / name / item
                    with path.open("rb") as handle:
                        snapshots[f"{name}.{item}"] = file_digest(handle, "sha256").hexdigest()
        if share_immutable:
            from immutable_inputs import prepare
            program, functions = prepare(runtime, context, compiled, entry, names, inputs)
        else:
            program = runtime.FusedKernelProgram(context, str(compiled), entry)
            config = {"default": {"use_cudagraph": "False"}}
            config.update({name: {"use_cudagraph": "True"} for name in names if name != entry})
            functions = program.make_program(1, config, inputs)
        cudart = ctypes.CDLL("libcudart.so")

        def synchronize():
            error = cudart.cudaDeviceSynchronize()
            if error:
                raise RuntimeError(f"cudaDeviceSynchronize returned {error}")

        upload_seconds = None
        for name in names:
            if name != entry and not name.startswith("softmax_"):
                continue
            directory = compiled / name
            cipher_inputs = inputs
            if input_overrides and name in input_overrides:
                cipher_inputs = runtime.RawInputsWrapper({**raw, **input_overrides[name]})
            metadata = compact_metadata if compact_metadata and name == entry else directory / "program_inputs"
            if save_inputs or replay_inputs:
                path = (save_inputs or replay_inputs) / f"{name}.ct"
                if save_inputs:
                    generator.generate_and_serialize_ciphertexts(str(path), str(metadata),
                                                                 cipher_inputs, encryption_context)
                with path.open("rb") as handle:
                    snapshots[path.name] = file_digest(handle, "sha256").hexdigest()
                encrypted = runtime.IOGenerator.deserialize_ciphertexts(context, str(path))
            else:
                encrypted = generator.generate_ciphertext_inputs(str(metadata), cipher_inputs, encryption_context)
            synchronize()
            started = time.perf_counter()
            if aliases and name == entry:
                operands = {key for key in encrypted if key.startswith(("K", "V"))}
                if set(aliases.values()) != operands:
                    raise ValueError("Compiled K/V copies must reference all compact inputs")
                encrypted = {**{key: value for key, value in encrypted.items() if key not in operands},
                             **{target: encrypted[source] for target, source in aliases.items()}}
            functions[name].copy_ciphertext_inputs_to_gpu(str(directory / "inputs"), 1, encrypted)
            synchronize()
            if name == entry:
                upload_seconds = time.perf_counter() - started

        synchronize()
        setup_seconds = time.perf_counter() - setup_start
        mark("preparation")
        phase_start = time.time()
        times = []
        for repeat in range(repeats + warmups):
            synchronize()
            started = time.perf_counter()
            program.run()
            synchronize()
            elapsed = time.perf_counter() - started
            print(json.dumps({"entry": entry, "warmup": repeat < warmups, "seconds": elapsed}), flush=True)
            if repeat >= warmups:
                times.append(elapsed)
        encrypted_outputs = functions[entry].get_program_outputs()
        synchronize()
        phase_end = time.time()
        mark("evaluation_and_retrieval")
        (output / "stages-repeat-0.json").write_text(json.dumps({"stages": [{"boundaries": boundaries}]}, indent=2) + "\n")
        actual = {name: np.asarray(encryptor.decrypt_and_decode(value, output_scale))
                  for name, value in encrypted_outputs.items()}
        if not all(np.isfinite(value).all() for value in actual.values()):
            raise RuntimeError("Decrypted output contains nonfinite values")
        np.savez_compressed(output / "decrypted.npz", **actual)
        if profile:
            import torch
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                   torch.profiler.ProfilerActivity.CUDA]) as prof:
                with torch.profiler.record_function(entry):
                    program.run()
                    synchronize()
            export_profile(prof, output)
    finally:
        sampler.terminate()
        sampler.wait()
        memory_file.close()
        for name in names:
            for temporary in ("evalkeys", "plaintexts"):
                (compiled / name / temporary).unlink(missing_ok=True)
    samples = []
    for line in (output / "memory.csv").read_text().splitlines():
        timestamp, used = line.rsplit(",", 1)
        epoch = datetime.strptime(timestamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        samples.append([epoch, int(used.strip())])
    evaluation = [used for timestamp, used in samples if phase_start <= timestamp <= phase_end]
    if len(evaluation) < 3:
        raise RuntimeError("Too few independent device-memory samples during evaluation")
    report = {
        "schema_version": 2, "backend": "Cerium", "entry": entry, "gpu": gpu,
        "device_total_mib": device_total_mib,
        "host": socket.gethostname(), "runtime_environment": runtime_environment(),
        "immutable_input_policy": "shared logical plaintext/key descriptors" if share_immutable else "native per-function storage",
        "scalar_encoding_policy": scalar_control["policy"],
        "trial": trial, "warmups": warmups, "seconds": times,
        "entry_upload_seconds": upload_seconds,
        **({"serialized_input_sha256": snapshots} if snapshots else {}),
        "median_seconds": float(np.median(times)), "setup_seconds": setup_seconds,
        "peak_device_mib": max(evaluation),
        "process_setup_and_evaluation_peak_device_mib": max(used for timestamp, used in samples
                                                           if timestamp <= phase_end),
        "memory_samples": len(evaluation), "memory_sampler": "independent nvidia-smi process, 20 ms requested",
        "evaluation_start_epoch": phase_start, "evaluation_end_epoch": phase_end,
        "max_imaginary_output": max(float(np.max(abs(value.imag))) for value in actual.values()),
        "profile_collected_after_timed_repeats": profile,
    }
    (output / "measurement.json").write_text(json.dumps(report, indent=2) + "\n")
    return actual, report
