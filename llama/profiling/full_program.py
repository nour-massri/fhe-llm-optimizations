"""Tiled 32-block Llama using released Cerium operators and weight layouts."""

import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "attention"))

from attention_operations import evaluate


def alias_function(llama, builder, original_name, alias_name):
    constructor = llama.CeriumFunction

    def renamed(name, *args):
        return constructor(alias_name if name == original_name else name, *args)

    llama.LlamaPlaintextInputs.clear()
    llama.LlamaCiphertextInputs.clear()
    llama.CeriumFunction = renamed
    try:
        builder()
    finally:
        llama.CeriumFunction = constructor


def build(root, tiles, schedule, layers=32, stable=True, reusable=False):
    sys.path.insert(0, str(root / "benchmarks/llama"))
    import llama_cerium as llama

    llama.configureBootstrapLVL(52)
    llama.TEST = False
    program = llama.CeriumProgram("tiled_llama", rns_bit_size=28, num_gpus=1)
    aliases = {}
    normalizers = None
    norms = {}
    projections = {}
    with program:
        llama.bootstrap_32K_35lvl_t1_vec_function()
        llama.bootstrap_32K_33lvl_t1_vec_function()
        for kind in ("att", "ffn"):
            llama.rmsnorm_function(kind)
            norms[kind, 0] = llama.__rmsnorm_function__[kind]
            if tiles > 1:
                name = f"rmsnorm_{kind}_1gpu"
                alias = f"rmsnorm_{kind}_rest_1gpu"
                alias_function(llama, lambda: llama.rmsnorm_function(kind), name, alias)
                norms[kind, 1] = llama.__rmsnorm_function__[kind]
                aliases[alias] = {"original": name, "kind": "normalization_after_first_tile"}
        llama.LlamaPlaintextInputs.clear()
        llama.softmax_128x128_vec_function()
        if tiles > 1:
            from reordered_softmax import Normalizer
            normalizers = Normalizer(llama)
        llama.LlamaPlaintextInputs.clear()
        llama.matmul_ct128x128_ct128x128_transpose_function("attention")
        llama.LlamaPlaintextInputs.clear()
        llama.matmul_ct128x128_ct128x128_function()
        for tile in range(tiles):
            name = "attention_matmul_qkv_1gpu"
            if tile:
                alias = f"attention_matmul_qkv_tile{tile}_1gpu"
                alias_function(llama, llama.attention_matmul_qkv_function, name, alias)
                aliases[alias] = {"original": name, "kind": "global_rope", "position_offset": 128 * tile}
            else:
                llama.LlamaPlaintextInputs.clear()
                llama.attention_matmul_qkv_function()
            projections[tile] = llama.__attention_matmul_qkv_function__
        llama.LlamaPlaintextInputs.clear()
        llama.attention_matmul_o_function()
        llama.LlamaPlaintextInputs.clear()
        llama.ffn_matmul_vw_function()
        llama.silu_function()
        llama.ffn_matmul_o_function()
        entry = f"llama_{layers}layers_{tiles}tiles_{schedule}" + ("_stable" if stable else "")
        entry += "_reusable" if reusable else ""
        with llama.CeriumFunction(entry, 1, 0):
            x = [[llama.CiphertextInput(f"X{tile}_{i}", 56, 2) for i in range(16)]
                 for tile in range(tiles)]
            for layer in range(layers):
                block = f"block{layer}"
                q, k, v = [], [], []
                for tile in range(tiles):
                    normalized = llama.CeriumFunctionCall(
                        norms["att", int(tile > 0)],
                        {f"X{i}": value for i, value in enumerate(x[tile])}, block,
                    )
                    projected = llama.CeriumFunctionCall(
                        projections[tile], {f"X{i}": normalized[f"res{i}"] for i in range(16)}, block,
                    )
                    q.append([projected[f"Q{i}"] for i in range(16)])
                    k.append([projected[f"K{i}"] for i in range(4)])
                    v.append([projected[f"V{i}"] for i in range(4)])

                def finish_tile(tile, attention):
                    projected = llama.attention_matmul_o(attention, block)
                    hidden = [a + b for a, b in zip(projected, x[tile])]
                    normalized = llama.CeriumFunctionCall(
                        norms["ffn", int(tile > 0)],
                        {f"X{i}": value for i, value in enumerate(hidden)}, block,
                    )
                    ffn = llama.ffn([normalized[f"res{i}"] for i in range(16)], block, False)
                    return [a + b for a, b in zip(ffn, hidden)]

                x = evaluate(llama, q, k, v, normalizers, schedule, finish_tile)
            for tile, values in enumerate(x):
                for i, value in enumerate(values):
                    llama.Output(f"out{tile}_{i}", value)
    return program, entry, aliases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tiles", type=int, required=True)
    parser.add_argument("--schedule", choices=("dense", "streaming"), required=True)
    parser.add_argument("--layers", type=int, default=32)
    parser.add_argument("--vregs", type=int, default=4096)
    parser.add_argument("--native-normalization", action="store_true")
    parser.add_argument("--reusable", action="store_true")
    args = parser.parse_args()
    if args.tiles > 1 and not args.reusable:
        parser.error("Multiple tiles require --reusable")
    args.output.mkdir(parents=True, exist_ok=False)
    program, entry, aliases = build(args.root, args.tiles, args.schedule, args.layers,
                                     not args.native_normalization, args.reusable)
    import llama_cerium as llama

    os.environ.update(CERIUM_PRINT_GRAPHS="0", CERIUM_REDUCTION_REWRITE="0",
                      CERIUM_BLOCK_SIZE="1024", CERIUM_HORIZONTAL_FUSION="0")
    llama.cerium_compile_function(program.get_functions()[entry], 1, args.vregs, 128,
                                   str(args.output.resolve()) + "/")
    for name, function in program.get_functions().items():
        if name.startswith("attention_global_"):
            llama.cerium_compile_function(function, 1, 2048, 128, str(args.output.resolve()) + "/")
    (args.output / "aliases.json").write_text(json.dumps(aliases, indent=2) + "\n")


if __name__ == "__main__":
    main()
