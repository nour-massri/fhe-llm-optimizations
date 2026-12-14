"""Run each comparison in fresh processes on one GPU."""

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

# Control, variant, trial indices and expected vector bootstrap counts.
PAIRS = {
    "maximum": ("max-control", "reordered", (0, 2), (3936, 2368)),
    "qk": ("qk-control", "ordinary-qk", (0,), (3600, 3600)),
    "combined": ("baseline", "combined", (0, 1, 2), (3600, 2368)),
    "self-fill": ("combined", "self-fill", (0, 1, 2), (2368, 2032)),
    "direct": ("direct-control", "self-fill", (3,), (3600, 2032)),
}


def run(out, label, case, trial=0, *options):
    folder = out / label
    result = subprocess.run([
        sys.executable, "attention/run.py", "--fixture", out / "prefix.npz",
        "--output", folder, "--case", case, "--key", str(trial), *options,
    ])
    # A failed accuracy check still produces a measurement.
    path = folder / "result/measurement.json"
    if result.returncode not in (0, 2) or not path.exists():
        raise RuntimeError(f"{label} failed with exit code {result.returncode}")
    record = json.loads(path.read_text())
    if record["status"] != ("fail" if result.returncode else "pass"):
        raise ValueError(f"Unexpected exit status for {label}")
    return record


def preliminary(out):
    with TemporaryDirectory(dir=out) as temp:
        shared = Path(temp) / "inputs"
        dense = run(out, "dense", "baseline", 0, "--schedule", "dense",
                    "--entry-vregs", "16384", "--save-inputs", shared)
        stream = run(out, "streaming", "baseline", 0, "--replay-inputs", shared)
        for field in ("serialized_input_sha256", "decoded_sha256"):
            if not dense[field] or dense[field] != stream[field]:
                raise ValueError(f"Streaming replay mismatch in {field}")
    yield "streaming", 0, dense, stream
    compact = run(out, "shared-kv", "baseline")
    metadata = out / "shared-kv/compiled/prefill_attention/program_inputs"
    copied = run(out, "copied-kv", "copied-kv", 0, "--compact-metadata", metadata)
    if (copied["kv_ciphertexts"], compact["kv_ciphertexts"]) != (288, 64):
        raise ValueError("Expected 288 copied and 64 shared K/V ciphertexts")
    yield "shared-kv", 0, copied, compact
    nine = run(out, "nine-limb-qk", "baseline")
    eight = run(out, "eight-limb-qk", "trimmed-qk")
    if (nine["qk_limbs"], eight["qk_limbs"]) != (9, 8):
        raise ValueError("Expected nine and eight Q/K input limbs")
    yield "qk-limbs", 0, nine, eight


def experiments(out, mode):
    if mode in ("preliminary", "all"):
        yield from preliminary(out)
    for name, (control, variant, trials, _) in PAIRS.items():
        if mode not in (name, "all"):
            continue
        for trial in trials:
            order = (variant, control) if trial % 2 else (control, variant)
            records = {case: run(out, f"{name}-{case}-{trial}", case, trial) for case in order}
            yield name, trial, records[control], records[variant]


def main(mode, out):
    if out.exists():
        sys.exit(f"{out} already exists. Choose a new output directory.")
    subprocess.run([sys.executable, "scripts/make_fixture.py", "--cerium",
                    os.environ["CERIUM_ROOT"], "--output", out / "prefix.npz"], check=True)
    failed = False
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["comparison", "trial", "arm", "seconds", "peak_mib",
                         "vector_bootstraps", "relative_l2", "worst_head_relative_l2", "status"])
        for name, trial, control, variant in experiments(out, mode):
            for field in ("gpu", "fixture_sha256"):
                if control[field] != variant[field]:
                    raise ValueError(f"{name} trial {trial} used a different {field}")
            expected = PAIRS[name][3] if name in PAIRS else (3600, 3600)
            if (control["vector_bootstrap_calls"], variant["vector_bootstrap_calls"]) != expected:
                raise ValueError(f"Unexpected bootstrap counts for {name} trial {trial}")
            for role, arm in (("control", control), ("variant", variant)):
                writer.writerow([name, trial, role, arm["median_seconds"], arm["peak_device_mib"],
                                 arm["vector_bootstrap_calls"], arm["matched"]["relative_l2"],
                                 arm["worst_head_relative_l2"], arm["status"]])
                failed |= arm["status"] == "fail"
            file.flush()
    print(f"Measurements saved to {out / 'summary.csv'}")
    if failed:
        print("At least one measurement exceeded the 1% error limit.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2])))
