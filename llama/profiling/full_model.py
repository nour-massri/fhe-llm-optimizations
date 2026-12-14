"""Measure an actual encrypted transformer stack and the online first-logit path."""

import argparse
import ctypes
from datetime import datetime
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))

from clear_reference import residual
from full_runtime import ModelCache, add_global_rope, prepare_program, stage_program
from runtime_helpers import gpu_uuid, runtime_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--contexts", type=int, nargs="+", default=[128])
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--chunk-layers", type=int)
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--reusable", action="store_true")
    parser.add_argument("--share-immutable", action="store_true")
    parser.add_argument("--schedules", nargs="+", choices=("dense", "streaming"), default=["dense", "streaming"])
    parser.add_argument("--flat-case", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--check-circuit", action="store_true", help="Evaluate the FP64 circuit after timing")
    args = parser.parse_args()
    if args.chunk_layers and args.layers % args.chunk_layers:
        parser.error("Layer count must divide into complete encrypted stages")
    if args.flat_case and (len(args.contexts) != 1 or len(args.schedules) != 1 or args.trials != 1):
        parser.error("Flat case output requires one context, one schedule and one trial")
    if max(args.contexts) > 128 and not args.reusable:
        parser.error("Multiple tiles require --reusable")
    if args.profile and (args.layers != 32 or args.chunk_layers != 4 or args.warmups != 0 or args.repeats != 1):
        parser.error("Model profiling requires all 32 blocks in four-block stages, zero warmups and one repetition")
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.root / "benchmarks/llama"), str(args.root / "benchmarks/llama/llama_models")]
    import torch
    import torch.nn.functional as F
    import llama_runner as native
    import cerium.runtime as runtime
    from models.llama3 import model_params as params
    from models.llama3 import model_packed as packed
    import full_reference

    torch.set_num_threads(8)
    native.configureBootstrapLVL(52)
    checkpoint = args.root / "benchmarks/llama/llama_models/model_weights/Llama3.1-8B/consolidated.00.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    for name in ("tok_embeddings.weight", "norm.weight", "output.weight"):
        state[name] = state[name].float()
    eps = json.loads(checkpoint.with_name("params.json").read_text())["norm_eps"]
    with np.load(args.fixture) as data:
        all_tokens = data["tokens"].astype(np.int64)
    if len(all_tokens) <= max(args.contexts):
        raise ValueError("Frozen token fixture lacks the requested context and next-token label")
    references = {}
    with torch.no_grad():
        for length in args.contexts:
            token_ids = torch.from_numpy(all_tokens[:length])
            references[length] = full_reference.hidden(state, token_ids, args.layers, params, eps)
            np.save(args.output / f"ordinary-hidden-{length}.npy", references[length].numpy())
            print(json.dumps({"ordinary_reference_context": length, "layers": args.layers}), flush=True)
    with (args.stage / "model-prepared/static-inputs.pkl").open("rb") as handle:
        static = pickle.load(handle)
    identifier = gpu_uuid()
    os.environ.setdefault("CERIUM_GPU_UUID", identifier)
    gpu = subprocess.check_output(["nvidia-smi", "-i", identifier,
                                   "--query-gpu=name,uuid,driver_version", "--format=csv,noheader"], text=True).strip()
    device_total_mib = int(subprocess.check_output(["nvidia-smi", "-i", identifier,
        "--query-gpu=memory.total", "--format=csv,noheader,nounits"], text=True).strip())
    (args.output / "hardware.json").write_text(json.dumps({"gpu": gpu,
        "device_total_mib": device_total_mib, "runtime_environment": runtime_environment()}, indent=2) + "\n")
    context = runtime.Context(32768, native.Primes)
    offline_started = time.perf_counter()
    cache = None
    if not args.chunk_layers:
        cache = ModelCache(runtime, context, args.root, args.stage, args.layers, max(args.contexts) > 128)
        cache.offload()
    (args.output / "weight-cache.json").write_text(json.dumps({
        "seconds": time.perf_counter() - offline_started,
        "policy": "public weights loaded inside online stage timing" if args.chunk_layers else
                  "one shared managed copy per public encoded weight; host staging released per layer",
        "core_runtime": "unchanged; additive Python loader binding",
    }, indent=2) + "\n")
    cudart = ctypes.CDLL("libcudart.so")

    def synchronize():
        error = cudart.cudaDeviceSynchronize()
        if error:
            raise RuntimeError(f"CUDA synchronization failed: {error}")

    for length in args.contexts:
        tiles = (length + 127) // 128
        for trial in range(args.trials):
            schedules = args.schedules if trial % 2 == 0 else list(reversed(args.schedules))
            paired = {}
            for schedule in schedules:
                output = args.output if args.flat_case else args.output / f"context-{length}-trial-{trial}-{schedule}"
                if not args.flat_case:
                    output.mkdir()
                compiled = output / "compiled"
                entry, names, aliases = stage_program(args.root, args.stage, tiles,
                    args.chunk_layers or args.layers, schedule, compiled, args.reusable and tiles > 1)
                raw, _ = native.get_layer_inputs(0)
                raw.update(native.get_bootstrap_runner_inputs("b35", 14))
                raw.update(native.get_bootstrap_runner_inputs("b33", 19))
                raw.update(static)
                from native_inverse import inputs as inverse_inputs
                raw.update(inverse_inputs(native))
                add_global_rope(raw, params, tiles)
                mask = packed.pack_attention_mask(torch.ones(min(length, 128), min(length, 128)).tril()).numpy()
                primes = native.Primes
                scale = primes[15] * primes[14] / 64
                raw["att_mask"] = (mask, primes[8] * primes[7])
                raw["att_mask_full"] = (np.ones(32768), primes[8] * primes[7])
                if args.reusable:
                    for count in range(2, tiles + 1):
                        for name in ("att_mask", "att_mask_full"):
                            values, numeric_scale = raw[name]
                            raw[f"{name}_{count}"] = (values / count, numeric_scale)
                for tile in range(tiles):
                    raw.update({f"X{tile}_{i}": (np.zeros(32768, dtype=np.complex128), scale) for i in range(16)})
                from scalar_control import freeze
                scalar_control = freeze(raw, compiled, names)
                (output / "scalar-control.json").write_text(json.dumps(scalar_control, indent=2) + "\n")
                wrapped = runtime.RawInputsWrapper(raw)
                random.seed(20261207 + trial)
                seed = np.random.default_rng(20261207 + trial).integers(0, 2**32, size=8).tolist()
                encryption_context = runtime.CKKSEncryptorContext(context, native.generate_secret_key(32768, 32768),
                                                                 native.generate_secret_key(32768, 32), seed)
                encryptor = runtime.CKKSEncryptor(encryption_context, seed)
                generator = runtime.IOGenerator(context)
                log = (output / "memory.csv").open("w")
                sampler = subprocess.Popen(["nvidia-smi", "-i", identifier, "--query-gpu=timestamp,memory.used",
                                             "--format=csv,noheader,nounits", "-lms", "20"], stdout=log)
                setup_started = time.perf_counter()
                try:
                    for name in names:
                        directory = compiled / name
                        generator.generate_and_serialize_evalkeys(str(directory / "evalkeys"), str(directory / "program_inputs"), encryption_context)
                        generator.generate_and_serialize_plaintexts(str(directory / "plaintexts"), str(directory / "program_inputs"), wrapped)
                    if not args.chunk_layers:
                        if args.share_immutable:
                            from immutable_inputs import prepare
                            program, functions = prepare(runtime, context, compiled, entry, names, wrapped, cache, aliases)
                        else:
                            program, functions = prepare_program(runtime, context, compiled, entry, names, wrapped, cache, aliases)
                    synchronize()
                    setup_seconds = time.perf_counter() - setup_started
                    times, server_times, phases, stage_reports = [], [], [], []
                    decoded_last = None
                    for repeat in range(args.repeats + args.warmups):
                        if cache is not None:
                            cache.offload()
                        synchronize()
                        phase_start = time.time()
                        started = time.perf_counter()
                        with torch.no_grad():
                            embedding = F.embedding(torch.from_numpy(all_tokens[:length]), state["tok_embeddings.weight"].float())
                        samples = {}
                        if args.reusable:
                            samples.update({name: value for name, value in raw.items()
                                            if name.startswith(("att_mask_", "att_mask_full_"))})
                        for tile in range(tiles):
                            values = embedding[tile * 128:(tile + 1) * 128].numpy()
                            values = np.pad(values, ((0, 128 - len(values)), (0, 0)))
                            values = values.reshape(128, 16, 256).transpose(1, 0, 2).reshape(16, 32768)
                            samples.update({f"X{tile}_{i}": (row.astype(np.complex128) * (1j ** (i % 2)), scale)
                                            for i, row in enumerate(values)})
                        encrypted = generator.generate_ciphertext_inputs(str(compiled / entry / "program_inputs"),
                                                                         runtime.RawInputsWrapper(samples), encryption_context)
                        if not args.chunk_layers:
                            functions[entry].copy_ciphertext_inputs_to_gpu(str(compiled / entry / "inputs"), 1, encrypted)
                        masks_by_function = {}
                        for name in names:
                            if not name.startswith("softmax_"):
                                continue
                            masks = {key: value for key, value in raw.items() if key in ("att_mask", "att_mask_full")}
                            if "tiles" in name:
                                count = int(name.split("_")[1].replace("tiles", ""))
                                masks = {key: (value / count, numeric_scale) for key, (value, numeric_scale) in masks.items()}
                            encrypted_masks = generator.generate_ciphertext_inputs(str(compiled / name / "program_inputs"),
                                                                                    runtime.RawInputsWrapper(masks), encryption_context)
                            masks_by_function[name] = encrypted_masks
                            if not args.chunk_layers:
                                functions[name].copy_ciphertext_inputs_to_gpu(str(compiled / name / "inputs"), 1, encrypted_masks)
                        synchronize()
                        server_started = time.perf_counter()
                        if args.chunk_layers:
                            from encrypted_stack import run as run_stack
                            encrypted_outputs, stage_report = run_stack(runtime, context, args.root, args.stage,
                                compiled, entry, names, wrapped, aliases, encrypted, masks_by_function,
                                args.layers, args.chunk_layers, tiles, output / f"stages-repeat-{repeat}.json", args.share_immutable,
                                profile_directory=output if args.profile else None)
                        else:
                            program.run()
                            synchronize()
                        server_seconds = time.perf_counter() - server_started
                        if not args.chunk_layers:
                            encrypted_outputs = functions[entry].get_program_outputs()
                        outputs = []
                        imaginary = 0.0
                        for tile in range(tiles):
                            decoded = []
                            for i in range(16):
                                value = np.asarray(encryptor.decrypt_and_decode(encrypted_outputs[f"out{tile}_{i}"], scale)) / (1j ** (i % 2))
                                imaginary = max(imaginary, float(np.max(abs(value.imag))))
                                decoded.append(value.real)
                            outputs.append(np.stack(decoded).reshape(16, 128, 256).transpose(1, 0, 2).reshape(128, 4096))
                        decoded_last = np.concatenate(outputs)[:length]
                        if not np.isfinite(decoded_last).all():
                            raise RuntimeError("Nonfinite decrypted model hidden states")
                        with torch.no_grad():
                            first_logits = full_reference.logits(state, torch.from_numpy(decoded_last[-1:]), eps)
                        elapsed = time.perf_counter() - started
                        phase_end = time.time()
                        print(json.dumps({"context": length, "schedule": schedule, "layers": args.layers,
                                          "warmup": repeat < args.warmups, "server_seconds": server_seconds,
                                          "online_first_logit_seconds": elapsed}), flush=True)
                        if repeat >= args.warmups:
                            times.append(elapsed)
                            server_times.append(server_seconds)
                            phases.append((phase_start, phase_end))
                            if args.chunk_layers:
                                stage_reports.append(stage_report)
                    np.save(output / "hidden.npy", decoded_last)
                    np.save(output / "first-logits.npy", first_logits.numpy())
                    checks = {"hidden_vs_ordinary_fp32_model": residual(decoded_last, references[length].numpy())}
                    if paired:
                        checks["hidden_vs_other_schedule"] = residual(decoded_last, next(iter(paired.values())))
                    paired[schedule] = decoded_last.copy()
                    with torch.no_grad():
                        ordinary_logits = full_reference.logits(state, references[length][-1:], eps)
                        checks["first_logits_vs_ordinary_fp32_model"] = residual(first_logits.numpy(), ordinary_logits.numpy())
                        checks["first_token_agreement"] = bool(first_logits.argmax() == ordinary_logits.argmax())
                        checks["first_token_id"] = int(first_logits.argmax())
                        checks["ordinary_first_token_id"] = int(ordinary_logits.argmax())
                        checks["observed_next_token_id"] = int(all_tokens[length])
                        checks["last_position_next_token_nll"] = {
                            "encrypted_circuit": float(F.cross_entropy(first_logits, torch.tensor([int(all_tokens[length])]))),
                            "ordinary_fp32": float(F.cross_entropy(ordinary_logits, torch.tensor([int(all_tokens[length])]))),
                        }
                        if args.layers == 32:
                            losses = {"encrypted_circuit": 0.0, "ordinary_fp32": 0.0}
                            agreements = 0
                            for start in range(0, length, 16):
                                stop = min(length, start + 16)
                                labels = torch.from_numpy(all_tokens[start + 1:stop + 1])
                                circuit_logits = full_reference.logits(state, torch.from_numpy(decoded_last[start:stop]), eps)
                                exact_logits = full_reference.logits(state, references[length][start:stop], eps)
                                losses["encrypted_circuit"] += float(F.cross_entropy(circuit_logits, labels, reduction="sum"))
                                losses["ordinary_fp32"] += float(F.cross_entropy(exact_logits, labels, reduction="sum"))
                                agreements += int((circuit_logits.argmax(-1) == exact_logits.argmax(-1)).sum())
                            checks["teacher_forced_token_count"] = length
                            checks["teacher_forced_score_scope"] = "full-window diagnostic; native approximation is not perfectly prefix invariant"
                            checks["teacher_forced_mean_nll"] = {name: total / length for name, total in losses.items()}
                            checks["teacher_forced_next_token_agreement"] = agreements / length
                    report = {"backend": "Cerium", "gpu": gpu, "layers": args.layers,
                              "profiled": args.profile,
                              "profile_scope": "all eight distinct four-block encrypted compute stages; all 32 blocks; diagnostic timing" if args.profile else None,
                              "runtime_environment": runtime_environment(),
                              "device_total_mib": device_total_mib,
                              "scope": "full 32-block pipeline" if args.layers == 32 else f"{args.layers}-block integration control",
                              "chunk_layers": args.chunk_layers, "stage_reports": stage_reports,
                              "context": length, "packed_positions": tiles * 128, "schedule": schedule, "trial": trial,
                              "warmups": args.warmups, "repeats": args.repeats, "setup_seconds": setup_seconds,
                              "server_seconds": server_times, "online_first_logit_seconds": times,
                              "median_seconds": float(np.median(times)), "max_unexpected_imaginary": imaginary,
                              "quality_checks": checks, "status": "measured_pending_validation",
                              "online_boundary": "token IDs through plaintext embedding, local encryption/H2D, encrypted blocks, D2H/decryption and plaintext final norm/head; no network simulation",
                              "weight_residency": "bounded public-weight stages; weight loading, graph setup and encrypted transfers included online" if args.chunk_layers else
                                                  "managed public weights offloaded to host before every repetition",
                              "helper_policy": "fixed reusable native primitives" if args.reusable else "per-visible-tile-count normalizer",
                              "scalar_encoding_policy": scalar_control["policy"],
                              "immutable_input_policy": "shared logical plaintext/key descriptors" if args.share_immutable else "native per-function storage",
                              "fixture_sha256": sha256(args.fixture.read_bytes()).hexdigest(),
                              "tokens_sha256": sha256(all_tokens[:length + 1].tobytes()).hexdigest()}
                finally:
                    sampler.terminate()
                    sampler.wait()
                    log.close()
                    for name in names:
                        for item in ("evalkeys", "plaintexts"):
                            (compiled / name / item).unlink(missing_ok=True)
                samples = []
                for line in (output / "memory.csv").read_text().splitlines():
                    timestamp, used = line.rsplit(",", 1)
                    epoch = datetime.strptime(timestamp.strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                    samples.append((epoch, int(used.strip())))
                evaluation = [used for timestamp, used in samples if any(a <= timestamp <= b for a, b in phases)]
                if len(evaluation) < 3:
                    raise RuntimeError("Too few independent online device-memory samples")
                report.update(peak_device_mib=max(evaluation), process_peak_device_mib=max(used for _, used in samples),
                              memory_samples=len(evaluation), memory_sampler="independent nvidia-smi, 20 ms requested")
                if args.check_circuit:
                    with torch.no_grad():
                        expected = full_reference.hidden(state, torch.from_numpy(all_tokens[:length]),
                                                         args.layers, params, eps, circuit=True).numpy()
                    checks["hidden_vs_fp64_circuit"] = residual(decoded_last, expected)
                    checks["fp64_circuit_vs_ordinary"] = residual(expected, references[length].numpy())
                (output / "measurement.json").write_text(json.dumps(report, indent=2) + "\n")
                if not args.chunk_layers:
                    del functions, program
                del encrypted, encrypted_masks, encrypted_outputs, encryptor, encryption_context, wrapped, masks_by_function
                gc.collect()
                if cache is not None:
                    cache.offload()
                synchronize()


if __name__ == "__main__":
    main()
