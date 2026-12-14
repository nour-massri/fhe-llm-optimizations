"""Prepare public constants and norm weights for global-position tiled Llama."""

import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
import pickle
import sys

import numpy as np


def digest(path):
    h = sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def input_names(path, wanted):
    active = False
    names = set()
    for line in path.read_text().splitlines():
        if line.endswith("Stream:"):
            active = line in wanted
        elif line == ";":
            active = False
        elif active and "|" in line:
            names.add(line.split("|")[1].strip().split(":")[0])
    return names


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path[:0] = [str(args.root / "benchmarks/llama"),
                   str(args.root / "benchmarks/llama/llama_models")]
    import torch
    import llama_runner as native
    import cerium.runtime as runtime
    from models.llama3 import model_params as params

    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    native.configureBootstrapLVL(52)
    original = args.root / "benchmarks/llama/outputs/compiled"
    weights = args.root / "benchmarks/llama/llama_plaintexts"
    names = set()
    for path in original.glob("*/program_inputs"):
        if not path.parent.name.startswith("llama_"):
            names |= input_names(path, ("Plaintext Stream:", "Scalar Stream:"))
    source = args.root / "benchmarks/llama/llama_models/params/params_block0.pkl"
    print("Reading original packed block-0 parameters for public constants", flush=True)
    with source.open("rb") as handle:
        values = pickle.load(handle)
    static = {name: values[name] for name in names if name in values}
    norm_names = set()
    for kind in ("att", "ffn"):
        norm_names |= input_names(original / f"rmsnorm_{kind}_1gpu/remapable_inputs", ("Remapable Stream:",))
    norm_zero = {name: values[name] for name in norm_names}
    del values
    gc.collect()
    with (args.output / "static-inputs.pkl").open("wb") as handle:
        pickle.dump(static, handle, protocol=5)
    checkpoint = args.root / "benchmarks/llama/llama_models/model_weights/Llama3.1-8B/consolidated.00.pth"
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model_config = json.loads(checkpoint.with_name("params.json").read_text())
    context = runtime.Context(32768, native.Primes)
    generator = runtime.IOGenerator(context)
    controls = {}
    for layer in range(32):
        for kind, checkpoint_name in (("att", "attention_norm"), ("ffn", "ffn_norm")):
            module = params.RMSNorm2(layer, kind, 4096, eps=model_config["norm_eps"])
            with torch.no_grad():
                module.weight.copy_(state[f"layers.{layer}.{checkpoint_name}.weight"])
                raw = module()
            relevant = input_names(original / f"rmsnorm_{kind}_1gpu/remapable_inputs", ("Remapable Stream:",))
            if layer == 0:
                errors = []
                for name in relevant:
                    actual, scale = raw[name]
                    expected, expected_scale = norm_zero[name]
                    errors.append(float(np.max(abs(np.asarray(actual) - np.asarray(expected)))))
                    errors.append(abs(scale - expected_scale) / abs(expected_scale))
                controls[kind] = max(errors)
                if controls[kind] > 1e-12:
                    raise RuntimeError(f"Checkpoint-derived {kind} norm differs from original packed parameters: {controls[kind]}")
            folder = args.output / f"rmsnorm_{kind}_rest"
            folder.mkdir(exist_ok=True)
            target = folder / f"block{layer}"
            if layer < 2 or layer > 28:
                target.symlink_to(weights / f"rmsnorm_{kind}/block{layer}")
            else:
                for name in relevant:
                    value, scale = raw[name]
                    value = np.asarray(value).copy()
                    value[:256] = value[256:512]
                    raw[name] = (value, scale)
                wrapped = runtime.RawInputsWrapper(raw)
                generator.generate_and_serialize_remapables(
                    str(target), str(original / f"rmsnorm_{kind}_1gpu/remapable_inputs"), wrapped,
                )
        print("Prepared normalization for layer", layer, flush=True)
    manifest = {
        "scope": "public model data only; original encoded projection/FFN weights reused read-only",
        "static_input_names": sorted(static), "normalization_control_max_errors": controls,
        "packed_parameter_source": str(source), "packed_parameter_sha256": digest(source),
        "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
        "global_first_token_rule": "original first tile unchanged; subsequent tiles use ordinary-token norm bounds",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
