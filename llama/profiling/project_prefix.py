"""Export native encrypted block-zero K/V for a 127-position cached prefix."""
from pathlib import Path
import os
import pickle

import numpy as np

from full_runtime import METADATA, calls


ENTRY = "prefix_layer0_projected_kv"


def compile_prefix(llama, build):
    program = llama.CeriumProgram(ENTRY, rns_bit_size=28, num_gpus=1)
    with program:
        llama.bootstrap_32K_35lvl_t1_vec_function()
        llama.rmsnorm_function("att")
        llama.LlamaPlaintextInputs.clear()
        llama.attention_matmul_qkv_function()
        with llama.CeriumFunction(ENTRY, 1, 0):
            x = {f"X{i}": llama.CiphertextInput(f"X{i}", 56, 2) for i in range(16)}
            y = llama.CeriumFunctionCall(llama.__rmsnorm_function__["att"], x, "block0")
            qkv = llama.CeriumFunctionCall(llama.__attention_matmul_qkv_function__,
                                          {f"X{i}": y[f"res{i}"] for i in range(16)}, "block0")
            for kind in ("K", "V"):
                for i in range(4):
                    llama.Output(f"{kind}0_{i}", qkv[f"{kind}{i}"])
    os.environ.update(CERIUM_PRINT_GRAPHS="0", CERIUM_REDUCTION_REWRITE="0",
                      CERIUM_BLOCK_SIZE="1024", CERIUM_HORIZONTAL_FUSION="0")
    build.mkdir(parents=True, exist_ok=True)
    llama.cerium_compile_function(program.get_functions()[ENTRY], 1, 4096, 128,
                                 str(build.resolve()) + "/")


def stage(args):
    original = args.root / "benchmarks/llama/outputs/compiled"
    destination = args.output / "projected-prefix"
    pending, names = [ENTRY], []
    while pending:
        name = pending.pop()
        if name in names:
            continue
        source = args.projection_build / name / "output" if name == ENTRY else original / name
        target = destination / name
        target.mkdir(parents=True)
        for item in METADATA:
            (target / item).write_bytes((source / item).read_bytes())
        (target / "function_map_0.so").symlink_to(source / "function_map_0.so")
        names.append(name)
        pending.extend(calls(target))
    return destination, names


def project(args, runtime, native, context, key, generator, sync):
    import torch

    import full_runtime
    from immutable_inputs import prepare
    from native_inverse import inputs as inverse_inputs
    from scalar_control import freeze

    checkpoint = args.root / "benchmarks/llama/llama_models/model_weights/Llama3.1-8B/consolidated.00.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    with np.load(args.fixture) as fixture:
        tokens = torch.from_numpy(fixture["tokens"][:127].astype(np.int64))
    embeddings = state["tok_embeddings.weight"][tokens].float().numpy()
    embeddings = np.pad(embeddings, ((0, 1), (0, 0))).reshape(128, 16, 256)
    embeddings = embeddings.transpose(1, 0, 2).reshape(16, 32768)
    primes = native.Primes
    scale = primes[15] * primes[14] / 64
    raw, _ = native.get_layer_inputs(0)
    raw.update(native.get_bootstrap_runner_inputs("b35", 14))
    with (args.stage / "model-prepared/static-inputs.pkl").open("rb") as data:
        raw.update(pickle.load(data))
    raw.update(inverse_inputs(native))
    raw.update({f"X{i}": (row.astype(np.complex128) * (1j ** (i % 2)), scale)
                for i, row in enumerate(embeddings)})
    compiled, names = stage(args)
    freeze(raw, compiled, names)
    inputs = runtime.RawInputsWrapper(raw)
    for name in names:
        directory = compiled / name
        metadata = str(directory / "program_inputs")
        generator.generate_and_serialize_evalkeys(str(directory / "evalkeys"), metadata, key)
        generator.generate_and_serialize_plaintexts(str(directory / "plaintexts"), metadata, inputs)
    weights = full_runtime.WEIGHT_KINDS
    try:
        full_runtime.WEIGHT_KINDS = ("rmsnorm_att", "attention_matmul_qkv")
        cache = full_runtime.ModelCache(runtime, context, args.root, args.stage, 1)
    finally:
        full_runtime.WEIGHT_KINDS = weights
    cache.offload()
    program, functions = prepare(runtime, context, compiled, ENTRY, names, inputs, cache, {})
    encrypted = generator.generate_ciphertext_inputs(str(compiled / ENTRY / "program_inputs"), inputs, key)
    functions[ENTRY].copy_ciphertext_inputs_to_gpu(str(compiled / ENTRY / "inputs"), 1, encrypted)
    sync()
    program.run()
    sync()
    result = functions[ENTRY].get_program_outputs()
    sync()
    assert set(result) == {f"{kind}0_{i}" for kind in ("K", "V") for i in range(4)}
    return result
