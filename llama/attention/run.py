"""Build and measure the reported Cerium attention circuits."""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

from circuit import build
from clear_reference import attention, residual
from immutable_inputs import calls as compiled_children
from native_inverse import inputs as inverse_inputs
from preliminary import check_kv, check_qk, kv_aliases
from qk_circuit import CORE, alternative_inputs, permutation_inputs
from qk_level7 import scales
from runtime_helpers import execute

BOOTSTRAP = "bootstrap_32K_35lvl_t1_vec"
ORDER = np.arange(32).reshape(4, 2, 4).transpose(0, 2, 1).ravel()
# Recorded entry BCUs, ordinary QK, tile-first max, later inverse steps, denominator ×8, centered lift.
CASES = {
    "native": (128, False, False, 12, False, False),
    "centered": (128, False, False, 12, False, True),
    "rounded": (0, True, True, 18, True, True),
    "max-control": (128, False, False, 18, False, True),
    "reordered": (128, False, True, 18, False, True),
    "qk-control": (0, False, False, 12, False, True),
    "ordinary-qk": (0, True, False, 12, False, True),
    "baseline": (128, False, False, 12, True, True),
    "direct-control": (0, False, False, 12, True, True),
    "combined": (0, True, True, 18, True, True),
    "self-fill": (0, True, True, 12, True, True),
    "copied-kv": (128, False, False, 12, True, True),
    "trimmed-qk": (128, False, False, 12, True, True),
}


def compile_program(llama, args, compiled):
    program, entry = build(llama, args)
    generated = compiled.parent / "generated"
    generated.mkdir()
    compiled.mkdir()
    functions = program.get_functions()
    if args.centered:
        source = Path(__file__).resolve().parents[1] / "runtime" / "center_bootstrap.py"
        subprocess.run([sys.executable, str(source), "--cerium", str(args.cerium),
                        "--output", str(generated / "centered"), "--jobs", str(args.jobs)], check=True)
    if args.case == "rounded":
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
        import round_rescale
        if not round_rescale.HELPERS.issubset(functions):
            raise ValueError("Missing comparator helpers")
    for name, function in functions.items():
        folder = generated / name
        if name == BOOTSTRAP and args.centered:
            folder = generated / "centered" / name
        else:
            bcus = args.entry_bcus if name == entry else {BOOTSTRAP: 64, CORE: 192}.get(name, 128)
            block_size = "256" if name in (CORE, "matmul_ct128x128_ct128x128") else "1024"
            os.environ.update(CERIUM_PRINT_GRAPHS="0", CERIUM_REDUCTION_REWRITE="0",
                              CERIUM_HORIZONTAL_FUSION="0" if name == entry else "1",
                              CERIUM_BLOCK_SIZE=block_size)
            print(f"Compiling {name}", flush=True)
            registers = args.entry_vregs if name == entry else 4096
            llama.cerium_compile_function(function, 1, registers, bcus, str(generated) + "/")
            make = ["make", "-C", str(args.cerium / "benchmarks/llama"), f"FNAME={name}",
                    f"DIR={folder}", "CUDA_ARCHITECTURES=89", "CXX=g++-12"]
            if args.case == "rounded" and name in round_rescale.HELPERS:
                make.append(f"CERIUM_KERNELS_PATH={round_rescale.patch(args.cerium, folder)}")
            subprocess.run([*make, "build_dir", "output_dir"], check=True)
            subprocess.run([*make, "-j", str(args.jobs), "all"], check=True)
        target = compiled / name
        shutil.copytree(folder / "output", target)
    return entry


def prepare_inputs(native, reference, args, q, k, v):
    native.configureBootstrapLVL(52)
    primes = native.Primes
    raw, _ = native.get_matmul_ct128x128_ct128x128_transpose_inputs()
    if args.denominator:
        from inspect import getsource
        source = getsource(native.get_softmax_inputs)
        old = "softmax_bs_div = 1 << 13"
        if source.count(old) != 1:
            raise RuntimeError("Unexpected Cerium denominator encoding")
        scope = dict(vars(native))
        exec(source.replace(old, "softmax_bs_div = 1 << 10"), scope)
        softmax, _ = scope["get_softmax_inputs"]()
    else:
        softmax, _ = native.get_softmax_inputs()
    raw.update(softmax)
    raw.update(native.get_matmul_ct128x128_ct128x128_inputs())
    raw.update(native.get_bootstrap_runner_inputs("b35", 14))
    raw.update(inverse_inputs(native, args.inverse_steps))
    mask = reference.pack_attention_mask(reference.torch.ones(128, 128).tril())
    mask_scale = primes[8] * primes[7]
    for name, values in (("att_mask", mask.numpy()), ("att_mask_full", np.ones(32768))):
        raw[name] = (values, mask_scale)
        for tiles in range(2, args.blocks + 1):
            raw[f"{name}_{tiles}"] = (values / tiles, mask_scale)
    if args.qk == "converted":
        score_factor = 1 / (80 * np.sqrt(128))
        for name, (values, scale) in alternative_inputs(primes).items():
            if name.startswith("kdiag_"):
                values = values * score_factor
            elif name.startswith(("ssreal_", "ssimag_")):
                values = values / score_factor
                scale = scales(primes)["score_mask"]
            raw[name] = (values, scale)
    if args.self_fill:
        mask_scale = scales(primes)["score_mask"]
        for prefix, phase in (("ssanchorselfreal", 1), ("ssanchorselfimag", 1j)):
            raw.update(permutation_inputs(prefix, "skew", phase, mask_scale, self_fill=True))
    data = (
        ("Q", q[ORDER], primes[8] * primes[7] * primes[6]),
        ("K", k, primes[8] * primes[5] * primes[4]),
        ("V", v, primes[9] * primes[8] * primes[7]),
    )
    if args.trimmed_qk:
        data = (("Q", q[ORDER], int(primes[7]) * int(primes[6])),
                ("K", k, int(primes[5]) * int(primes[4])), data[2])
    for tile in range(args.blocks):
        for name, values, scale in data:
            rows = values[:, 128 * tile:128 * (tile + 1)]
            packed = rows.transpose(1, 0, 2).reshape(128, len(values) // 2, 256)
            packed = packed.transpose(1, 0, 2).reshape(len(values) // 2, 32768)
            raw.update({f"{name}{tile}_{i}": (row, scale) for i, row in enumerate(packed)})
    return raw, primes[5] * primes[4] * primes[3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cerium", type=Path, default=os.environ.get("CERIUM_ROOT"))
    parser.add_argument("--fixture", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="combined")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--schedule", choices=("dense", "streaming"), default="streaming")
    parser.add_argument("--key", type=int, choices=range(10), default=0)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--entry-vregs", type=int, default=4096)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--warmups", type=int)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--program", type=Path, help="Cache a pristine build within this experiment")
    parser.add_argument("--compact-metadata", type=Path, help="Shared entry program_inputs for the copied-K/V arm")
    replay = parser.add_mutually_exclusive_group()
    replay.add_argument("--save-inputs", type=Path, help="Save serialized operands for the paired schedule")
    replay.add_argument("--replay-inputs", type=Path, help="Reuse serialized operands from the paired schedule")
    args = parser.parse_args()
    if not args.cerium or (not args.fixture and not args.compile_only):
        parser.error("Specify --cerium (or CERIUM_ROOT) and --fixture")
    if args.context < 128 or args.context % 128:
        parser.error("--context must be a positive multiple of 128")
    args.self_fill = args.case == "self-fill"
    args.copied_kv = args.case == "copied-kv"
    args.trimmed_qk = args.case == "trimmed-qk"
    if args.copied_kv and not args.compile_only and args.compact_metadata is None:
        parser.error("The copied-K/V arm needs the shared arm's --compact-metadata file")
    if (args.save_inputs or args.replay_inputs) and args.case not in (
        "baseline", "native", "centered", "combined", "rounded"
    ):
        parser.error("Unsupported replay circuit")
    args.cerium = args.cerium.resolve()
    args.output = args.output.resolve()
    args.blocks = args.context // 128
    (args.entry_bcus, converted, args.reordered_max,
     args.inverse_steps, args.denominator, args.centered) = CASES[args.case]
    if args.repeats is None:
        args.repeats = 3 if args.case == "native" else 1
    if args.warmups is None:
        args.warmups = 1 if args.case == "native" else 0
    if args.repeats < 1 or args.warmups < 0:
        parser.error("Use at least one repeat and a nonnegative warmup count")
    args.qk = "converted" if converted else "baseline"
    llama_path = args.cerium / "benchmarks/llama"
    sys.path[:0] = [str(llama_path), str(llama_path / "llama_models")]

    import llama_cerium as llama

    args.output.mkdir(parents=True)
    compiled = args.output / "compiled"
    if args.program:
        config = {k: getattr(args, k) for k in ("case", "schedule", "context", "entry_vregs", "entry_bcus")}
        manifest = args.program / "config.json"
        if not args.program.exists():
            args.program.mkdir(parents=True)
            entry = compile_program(llama, args, args.program / "compiled")
            manifest.write_text(json.dumps({"entry": entry, "config": config}))
        cached = json.loads(manifest.read_text())
        if cached["config"] != config:
            raise ValueError("Cached build does not match this circuit")
        entry = cached["entry"]
        shutil.copytree(args.program / "compiled", compiled)
    else:
        entry = compile_program(llama, args, compiled)
    if args.compile_only:
        return 0

    import llama_runner as native
    from models.llama3 import model_packed as reference

    with np.load(args.fixture) as fixture:
        q, k, v = [fixture[name].astype(np.float64)[:, :args.context] for name in ("q", "k", "v")]
    for values, heads in zip((q, k, v), (32, 8, 8)):
        if values.shape != (heads, args.context, 128):
            raise ValueError(f"Expected {(heads, args.context, 128)}, found {values.shape}")
    raw, output_scale = prepare_inputs(native, reference, args, q, k, v)
    result = args.output / "result"
    storage = {}
    if args.case in ("baseline", "direct-control", "copied-kv", "trimmed-qk"):
        storage.update(check_kv(compiled / entry, args.blocks, args.copied_kv) if not args.trimmed_qk else {})
    if args.case in ("baseline", "direct-control", "trimmed-qk"):
        storage.update(check_qk(compiled / entry, args.blocks, 8 if args.trimmed_qk else 9))
    names = [entry]
    for name in names:
        names.extend(child for child in compiled_children(compiled / name) if child not in names)
    actual, report = execute(args.cerium, compiled, entry, names, raw, result, args.key,
                             args.repeats, output_scale, args.profile, share_immutable=True, warmups=args.warmups,
                             compact_metadata=args.compact_metadata,
                             aliases=kv_aliases(args.blocks) if args.copied_kv else None,
                             save_inputs=args.save_inputs.resolve() if args.save_inputs else None,
                             replay_inputs=args.replay_inputs.resolve() if args.replay_inputs else None)
    rows = []
    for tile in range(args.blocks):
        packed = np.stack([actual[f"out{tile}_{i}"] for i in range(16)])
        heads = packed.reshape(16, 128, 256).transpose(1, 0, 2).reshape(128, 32, 128).transpose(1, 0, 2)
        rows.append(heads[np.argsort(ORDER)])
    decoded = np.concatenate(rows, axis=1)
    matched, exact = attention(q, k, v, args.context, True, args.reordered_max,
                               args.inverse_steps, corrected_sign=True, self_fill=args.self_fill)
    global_error = residual(decoded, matched)
    head_errors = [residual(a, b) for a, b in zip(decoded, matched)]
    worst_head = max(item["relative_l2"] for item in head_errors)
    passed = all(0 <= item["relative_l2"] <= 0.01 for item in [global_error, *head_errors])
    if args.case in ("combined", "rounded") and (args.save_inputs or args.replay_inputs):
        magnitudes = np.abs(decoded[ORDER]).reshape(16, 2, args.blocks, 128, 128)
        damaged = magnitudes.max(axis=(1, 3, 4)) > 1e20
        report["corrupted_by_tile"] = damaged.sum(axis=0).tolist()

    @lru_cache(None)
    def calls(name):
        nested = Counter()
        ir = (compiled / name / "functions0").read_text()
        for child in compiled_children(compiled / name):
            count = len(re.findall(r"(?m)^\s*\.function_name:\s*" + re.escape(child) + r"\s*$", ir))
            nested[child] += count
            for descendant, amount in calls(child).items():
                nested[descendant] += count * amount
        return nested

    report.update({
        "context": args.context, "schedule": args.schedule, "case": args.case,
        "centered_bootstrap": args.centered, "denominator_encoding": 8 if args.denominator else 1,
        "later_inverse_steps": args.inverse_steps, "first_tile_inverse_steps": 6,
        "entry_bcus": args.entry_bcus, "entry_vregs": args.entry_vregs,
        "vector_bootstrap_calls": calls(entry)[BOOTSTRAP],
        **storage,
        "decoded_sha256": sha256(decoded.tobytes()).hexdigest(),
        "fixture_sha256": sha256(args.fixture.read_bytes()).hexdigest(),
        "matched": global_error, "matched_by_head": head_errors,
        "exact_softmax": residual(decoded, exact), "worst_head_relative_l2": worst_head,
        "status": "pass" if passed else "fail",
    })
    if args.self_fill:
        combined, _ = attention(q, k, v, args.context, True, True, 18, corrected_sign=True)
        report.update(self_fill=True, alternate_merge=True,
                      exact_softmax_by_head=[residual(a, b) for a, b in zip(decoded, exact)],
                      vs_combined18=residual(decoded, combined),
                      vs_combined18_by_head=[residual(a, b) for a, b in zip(decoded, combined)])
    (result / "measurement.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if passed else 2


if __name__ == "__main__":
    sys.exit(main())
