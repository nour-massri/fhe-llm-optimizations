"""Run two projected-Q/K/V attention steps with retained encrypted K/V."""
import argparse
import ctypes
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))

from clear_reference import attention, residual
from full_runtime import METADATA, calls

ORDER = [0, 4, 1, 5, 2, 6, 3, 7, 8, 12, 9, 13, 10, 14, 11, 15,
         16, 20, 17, 21, 18, 22, 19, 23, 24, 28, 25, 29, 26, 30, 27, 31]


def compile_entry(llama, tiles, destination):
    from reordered_softmax import Normalizer

    program = llama.CeriumProgram("incremental_attention", rns_bit_size=28, num_gpus=1)
    entry = f"incremental_attention_{tiles}"
    with program:
        llama.bootstrap_32K_35lvl_t1_vec_function()
        llama.softmax_128x128_vec_function()
        normalizer = Normalizer(llama) if tiles > 1 else None
        llama.LlamaPlaintextInputs.clear()
        llama.matmul_ct128x128_ct128x128_transpose_function("attention")
        llama.LlamaPlaintextInputs.clear()
        llama.matmul_ct128x128_ct128x128_function()
        with llama.CeriumFunction(entry, 1, 0):
            q = [llama.CiphertextInput(f"Q{i}", 84, 9) for i in range(16)]
            cache = {}
            for kind, level in (("K", 9), ("V", 10)):
                for tile in range(tiles):
                    for i in range(4):
                        name = f"{kind}{tile}_{i}"
                        value = llama.CiphertextInput(name, 84, level)
                        if tiles == 1:
                            value += llama.CiphertextInput(f"append_{name}", 84, level)
                            llama.Output(f"cache_{name}", value)
                        cache[kind, tile, i] = value
            row = tiles - 1
            scores = {}
            weights = {}
            for head in range(0, 16, 2):
                for tile in range(tiles):
                    pair = llama.matmul_ct128x128_ct128x128_transpose(
                        q[head:head + 2], cache["K", tile, head // 4], "attention")
                    for i in range(2):
                        scores[row, tile, head + i] = pair[i].modswitch().modswitch()
                if tiles == 1:
                    pair = llama.softmax_128x128_vec(scores[0, 0, head], scores[0, 0, head + 1], "attention")
                    for i in range(2):
                        weights[0, head + i] = pair[i]
                else:
                    for tile, values in enumerate(normalizer.normalize(llama, row, scores, head)):
                        for i, value in enumerate(values):
                            weights[tile, head + i] = value
            for head in range(0, 16, 4):
                total = None
                for tile in range(tiles):
                    result = llama.matmul_ct128x128_ct128x128(
                        [weights[tile, head + i] for i in range(4)], cache["V", tile, head // 4], "attention")
                    total = result if total is None else [a + b for a, b in zip(total, result)]
                for i, value in enumerate(total):
                    llama.Output(f"out{head + i}", value)
    os.environ.update(CERIUM_PRINT_GRAPHS="0", CERIUM_REDUCTION_REWRITE="0",
                      CERIUM_BLOCK_SIZE="1024", CERIUM_HORIZONTAL_FUSION="0")
    destination.mkdir(parents=True, exist_ok=True)
    llama.cerium_compile_function(program.get_functions()[entry], 1, 4096, 128,
                                 str(destination.resolve()) + "/")
    if normalizer is not None:
        for function in normalizer.functions.values():
            llama.cerium_compile_function(function, 1, 2048, 128, str(destination.resolve()) + "/")


def stage_entry(args, tiles):
    entry = f"incremental_attention_{tiles}"
    compiled = args.output / f"step-{tiles}"
    original = args.root / "benchmarks/llama/outputs/compiled"
    pending, names = [entry], []
    while pending:
        name = pending.pop()
        if name in names:
            continue
        if name == entry:
            source = args.build / name / "output"
        elif name.startswith("attention_global_"):
            source = args.build / name / "output"
        else:
            source = original / name
        target = compiled / name
        target.mkdir(parents=True)
        for item in METADATA:
            (target / item).write_bytes((source / item).read_bytes())
        (target / "function_map_0.so").symlink_to(source / "function_map_0.so")
        names.append(name)
        pending.extend(calls(target))
    return compiled, entry, names


def packed_rows(array, first, stop, offset):
    rows = np.zeros((array.shape[0], 128, 128))
    rows[:, first - offset:stop - offset] = array[:, first:stop]
    return rows.transpose(1, 0, 2).reshape(128, array.shape[0] // 2, 256).transpose(1, 0, 2).reshape(-1, 32768)


def run(args):
    import cerium.runtime as runtime
    import llama_runner as native
    from immutable_inputs import prepare
    from models.llama3 import model_packed
    from native_inverse import inputs as inverse_inputs
    from runtime_helpers import gpu_uuid
    from scalar_control import freeze

    args.output.mkdir(parents=True, exist_ok=False)
    native.configureBootstrapLVL(52)
    primes = native.Primes
    raw, _ = native.get_matmul_ct128x128_ct128x128_transpose_inputs()
    softmax, _ = native.get_softmax_inputs()
    raw.update(softmax)
    raw.update(native.get_matmul_ct128x128_ct128x128_inputs())
    raw.update(native.get_bootstrap_runner_inputs("b35", 14))
    raw.update(inverse_inputs(native))
    torch = model_packed.torch
    raw["att_mask"] = (model_packed.pack_attention_mask(torch.ones(128, 128).tril()).numpy(), primes[8] * primes[7])
    full_mask = torch.zeros(128, 128)
    full_mask[:, 0] = 1
    # pack_attention_mask takes a square causal matrix and rearranges slots.
    raw["att_mask_2"] = (model_packed.pack_attention_mask(full_mask).numpy() / 2, primes[8] * primes[7])
    raw["att_mask_full_2"] = (np.ones(32768) / 2, primes[8] * primes[7])
    with np.load(args.fixture) as source:
        q, k, v = [source[name][:, :129].astype(np.float64) for name in ("q", "k", "v")]

    scales = {"Q": primes[8] * primes[7] * primes[6], "K": primes[8] * primes[5] * primes[4],
              "V": primes[9] * primes[8] * primes[7]}
    random.seed(20261207 + args.trial)
    seed = np.random.default_rng(20261207 + args.trial).integers(0, 2**32, size=8).tolist()
    context = runtime.Context(32768, primes)
    key = runtime.CKKSEncryptorContext(context, native.generate_secret_key(32768, 32768),
                                     native.generate_secret_key(32768, 32), seed)
    decryptor = runtime.CKKSEncryptor(key, seed)
    generator = runtime.IOGenerator(context)
    cuda = ctypes.CDLL("libcudart.so")

    def sync():
        code = cuda.cudaDeviceSynchronize()
        if code:
            raise RuntimeError(f"CUDA synchronization failed ({code})")

    def clock():
        return {"monotonic_ns": time.monotonic_ns(), "realtime_ns": time.time_ns()}

    projected = args.projection_build is not None
    retained = {}
    if projected:
        from project_prefix import project
        retained = project(args, runtime, native, context, key, generator, sync)
        gc.collect()
        sync()
    records = []
    for tiles, current in ((1, 127), (2, 128)):
        compiled, entry, names = stage_entry(args, tiles)
        data = dict(raw)
        for i, part in enumerate(packed_rows(q[ORDER], current, current + 1, 128 * (tiles - 1))):
            data[f"Q{i}"] = (part, scales["Q"])
        for kind, array in (("K", k), ("V", v)):
            if tiles == 1:
                if not projected:
                    for i, part in enumerate(packed_rows(array, 0, 127, 0)):
                        data[f"{kind}0_{i}"] = (part, scales[kind])
                for i, part in enumerate(packed_rows(array, 127, 128, 0)):
                    data[f"append_{kind}0_{i}"] = (part, scales[kind])
            else:
                for i, part in enumerate(packed_rows(array, 128, 129, 128)):
                    data[f"{kind}1_{i}"] = (part, scales[kind])
        freeze(data, compiled, names)
        inputs = runtime.RawInputsWrapper(data)
        for name in names:
            directory = compiled / name
            original_metadata = directory / "program_inputs"
            generator.generate_and_serialize_evalkeys(str(directory / "evalkeys"), str(original_metadata), key)
            generator.generate_and_serialize_plaintexts(str(directory / "plaintexts"), str(original_metadata), inputs)
        program, functions = prepare(runtime, context, compiled, entry, names, inputs)
        sync()
        uploads = []
        for name in names:
            directory = compiled / name
            metadata = directory / "program_inputs"
            if name != entry and not name.startswith("softmax_"):
                continue
            if name == entry and retained:
                filtered = directory / "new-ciphertext-inputs"
                filtered.write_text("".join(line for line in metadata.read_text().splitlines(keepends=True)
                                             if not any(f"| {cache_name}:" in line for cache_name in retained)))
                metadata = filtered
            new = generator.generate_ciphertext_inputs(str(metadata), inputs, key)
            if name == entry:
                assert not set(new).intersection(retained)
                new.update(retained)
            uploads.append((name, str(directory / "inputs"), new))
        boundaries = {"input_upload_start": clock()}
        for name, path, values in uploads:
            functions[name].copy_ciphertext_inputs_to_gpu(path, 1, values)
        sync()
        boundaries["compute_start"] = clock()
        program.run()
        sync()
        boundaries["compute_end"] = clock()
        outputs = functions[entry].get_program_outputs()
        sync()
        boundaries["output_end"] = clock()
        packed = np.stack([np.asarray(decryptor.decrypt_and_decode(
            outputs[f"out{i}"], primes[5] * primes[4] * primes[3])) for i in range(16)])
        heads = packed.reshape(16, 128, 256).transpose(1, 0, 2).reshape(128, 32, 128)
        actual = heads[current % 128][np.argsort(ORDER)]
        matched, exact = attention(q, k, v, current + 1, stable=True)
        cache_test = {}
        if tiles == 1:
            retained = {name.removeprefix("cache_"): value for name, value in outputs.items()
                        if name.startswith("cache_")}
            assert len(retained) == 8
            for kind, array in (("K", k), ("V", v)):
                decoded = np.stack([np.asarray(decryptor.decrypt_and_decode(
                    retained[f"{kind}0_{i}"], scales[kind])) for i in range(4)])
                cache_test[kind] = residual(decoded, packed_rows(array, 0, 128, 0))
        def elapsed(first, last):
            return (boundaries[last]["monotonic_ns"] - boundaries[first]["monotonic_ns"]) / 1.e9

        # Per tile: four ciphertexts of each kind, two RNS polynomial components,
        # 65,536 coefficients, 32-bit residues, nine K and ten V limbs.
        logical_tile_bytes = 4 * 2 * 65536 * 4 * (9 + 10)
        record = {"trial": args.trial, "prior_positions": current, "visible_positions": current + 1, "kv_heads": 8,
                  "packed_query_rows": 128, "nonzero_query_rows": 1, "key_tiles": tiles,
                  "reused_prior_tile_ciphertexts": 8 if tiles == 2 or projected else 0,
                  "prefix_cache_producer": "native block-0 RMSNorm and Q/K/V projection" if projected else "encrypted fixture",
                  "cache_decode_checks": cache_test, "entry": entry, "gpu": gpu_uuid(),
                  "matched": residual(actual, matched[:, current]), "ordinary": residual(actual, exact[:, current]),
                  "upload_seconds": elapsed("input_upload_start", "compute_start"),
                  "compute_seconds": elapsed("compute_start", "compute_end"),
                  "download_seconds": elapsed("compute_end", "output_end"),
                  "phase_boundaries": boundaries,
                  "prior_cache_ciphertext_payload_bytes": logical_tile_bytes,
                  "visible_cache_ciphertext_payload_bytes": logical_tile_bytes * tiles,
                  "retention_scope": "host RNS objects; payload excludes allocator and metadata overhead",
                  "diagnostic_decryption": "post-timer only; clear diagnostics never feed later steps",
                  "scope": "projected attention only; encrypted prior K/V retained on host between steps",
                  "fixture_sha256": sha256(args.fixture.read_bytes()).hexdigest()}
        records.append(record)
        (args.output / "measurements.json").write_text(json.dumps(records, indent=2) + "\n")
        print(json.dumps(record), flush=True)
        del program, functions, outputs, uploads
        gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--trial", type=int, default=0)
    parser.add_argument("--projection-build", type=Path)
    parser.add_argument("--compile-projection", action="store_true")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [str(args.root / "benchmarks/llama"), str(args.root / "benchmarks/llama/llama_models")]
    if args.compile_projection:
        import llama_cerium as llama
        from project_prefix import compile_prefix
        llama.configureBootstrapLVL(52)
        compile_prefix(llama, args.projection_build)
    elif args.compile:
        import llama_cerium as llama
        llama.configureBootstrapLVL(52)
        for tiles in (1, 2):
            compile_entry(llama, tiles, args.build)
    else:
        if args.output is None or args.fixture is None:
            parser.error("Evaluation requires --fixture and --output")
        if args.projection_build is not None and args.stage is None:
            parser.error("The native projection requires --stage")
        run(args)


if __name__ == "__main__":
    main()
