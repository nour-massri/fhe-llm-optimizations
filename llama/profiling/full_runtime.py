"""Public-weight sharing and metadata staging for native full-model runs."""

from hashlib import sha256
import json
from pathlib import Path
import re


METADATA = ("functions0", "inputs0", "program_inputs", "inputs_remapable0",
            "remapable_inputs", "calls", "compile_config")
WEIGHT_KINDS = ("attention_matmul_qkv", "attention_matmul_o", "rmsnorm_att",
                "rmsnorm_ffn", "ffn_matmul_vw", "ffn_matmul_o")


def calls(directory):
    return [line.strip() for line in (directory / "calls").read_text().splitlines()
            if line.strip() and line.strip() not in ("{", "}") and not line.lstrip().startswith("#")]


def stage_program(root, stage, tiles, layers, schedule, output, reusable=False):
    build = stage / (f"context-build-{layers}-{tiles}-{schedule}" if reusable else f"full-build-{layers}-{tiles}-{schedule}")
    entry = f"llama_{layers}layers_{tiles}tiles_{schedule}_stable"
    entry += "_reusable" if reusable else ""
    aliases = json.loads((build / "aliases.json").read_text())
    original = root / "benchmarks/llama/outputs/compiled"
    output.mkdir(parents=True, exist_ok=False)
    pending, names = [entry], []
    while pending:
        name = pending.pop()
        if name in names:
            continue
        alias = aliases.get(name)
        source = build / name / "output" if name == entry else original / name
        if alias:
            source = original / alias["original"]
        if name.startswith("attention_global_"):
            source = build / name / "output"
        target = output / name
        target.mkdir()
        for item in METADATA:
            text = (source / item).read_text()
            if alias and alias["kind"] == "global_rope":
                tile = alias["position_offset"] // 128
                text = re.sub(r"attention_mask_freqs_cis_(-?\d+)(?![\w])",
                              rf"attention_mask_freqs_cis_tile{tile}_\1", text)
            (target / item).write_text(text)
        (target / "function_map_0.so").symlink_to(source / "function_map_0.so")
        names.append(name)
        pending.extend(calls(target))
    manifest = {name: {item: sha256((output / name / item).read_bytes()).hexdigest()
                       for item in METADATA} for name in names}
    (output / "metadata-hashes.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return entry, names, aliases


def add_global_rope(raw, params, tiles):
    original = params.precompute_freqs_cis
    control = params.prepare_adjust_and_apply_rotary_embeddings_masks()
    import numpy as np
    for index, values in control.items():
        stored, _ = raw[f"attention_mask_freqs_cis_{index}"]
        if not np.array_equal(np.asarray(stored), values.numpy()):
            raise RuntimeError("Global RoPE offset-zero control differs from original parameters")
    for tile in range(1, tiles):
        offset = tile * 128

        def positioned(dim, end, theta=10000.0, use_scaled=False):
            return original(dim, end + offset, theta, use_scaled)[offset:offset + end]

        params.precompute_freqs_cis = positioned
        try:
            masks = params.prepare_adjust_and_apply_rotary_embeddings_masks()
        finally:
            params.precompute_freqs_cis = original
        for index, values in masks.items():
            _, scale = raw[f"attention_mask_freqs_cis_{index}"]
            raw[f"attention_mask_freqs_cis_tile{tile}_{index}"] = (values.numpy(), scale)


class ModelCache:
    """Own one managed copy of each encoded public weight, never an encrypted state."""

    def __init__(self, runtime, context, root, stage, layers, rest=False, start_layer=0):
        self.holders = {}
        original = root / "benchmarks/llama/outputs/compiled"
        weights = root / "benchmarks/llama/llama_plaintexts"
        for kind in WEIGHT_KINDS:
            variants = [False, True] if rest and kind.startswith("rmsnorm_") else [False]
            for ordinary_tile in variants:
                name = kind + ("_rest_1gpu" if ordinary_tile else "_1gpu")
                metadata = original / (kind + "_1gpu")
                holder = runtime.CeriumFunctionExecutor(context, name, True)
                holder.initialize_weight_holder(1)
                holder.create_remapable_offsets(str(metadata / "inputs_remapable"), 1)
                folder = stage / "model-prepared" / (kind + "_rest") if ordinary_tile else weights / kind
                for layer in range(layers):
                    block = f"block{layer}"
                    source_block = f"block{start_layer + layer}"
                    holder.generate_remapable_inputs(str(metadata / "remapable_inputs"),
                                                     str(folder / source_block), block, True)
                    holder.copy_remapable_inputs_to_device(str(metadata / "inputs_remapable"), 1, block, True)
                    holder.release_remapable_staging()
                    print(json.dumps({"weight_cache": name, "layer": start_layer + layer, "local_map_key": block}), flush=True)
                self.holders[name] = holder

    def attach(self, functions, aliases):
        for name, function in functions.items():
            key = aliases.get(name, {}).get("original", name)
            if aliases.get(name, {}).get("kind") == "normalization_after_first_tile":
                key = name
            if key in self.holders:
                function.share_remapables_from(self.holders[key])

    def offload(self):
        for holder in self.holders.values():
            holder.offload_remapables_to_host()


def prepare_program(runtime, context, compiled, entry, names, raw, cache, aliases):
    program = runtime.FusedKernelProgram(context, str(compiled), entry)
    functions = program.prepare_functions(1, {"default": {"use_cudagraph": "False"}}, raw)
    for name, function in functions.items():
        function.copy_inputs_to_device(str(compiled / name / "inputs"), 1)
        function.create_remapable_offsets(str(compiled / name / "inputs_remapable"), 1)
    cache.attach(functions, aliases)
    visited = set()

    def prepare(name):
        if name in visited:
            return
        for child in calls(compiled / name):
            prepare(child)
        if name == entry or name == "silu":
            functions[name].create_program_multithread()
        else:
            functions[name].create_cuda_graph()
        visited.add(name)

    prepare(entry)
    return program, functions
