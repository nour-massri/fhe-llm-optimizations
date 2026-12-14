"""Run each comparison in fresh processes on one GPU."""

import csv
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from report import CIRCUITS, FIELDS, measurement, summarize

# Control, variant, trial indices and expected vector bootstrap counts.
PAIRS = {
    "maximum": ("max-control", "reordered", (0, 2), (3936, 2368)),
    "qk": ("qk-control", "ordinary-qk", (0, 6, 7), (3600, 3600)),
    "combined": ("baseline", "combined", (0, 1, 2), (3600, 2368)),
    "self-fill": ("combined", "self-fill", (0, 1, 2), (2368, 2032)),
    "direct": ("direct-control", "self-fill", (3,), (3600, 2032)),
}


def run(out, label, case, trial=0, *options):
    folder = out / label
    # Keys change runtime inputs only. Copy pristine metadata before the loader rewrites it.
    if case in ("direct-control", "combined", "self-fill", "ordinary-qk", "qk-control"):
        cached = out / "programs" / case
        options = (*options, "--program", cached)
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
    if (record["trial"], record["case"], record["warmups"]) != (trial, case, 0):
        raise ValueError(f"Unexpected configuration for {label}")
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


def replays(out):
    for name, length, key, left, right in (
        ("bootstrap", 128, 1, "native", "centered"),
        ("comparator", 1024, 5, "combined", "rounded"),
    ):
        with TemporaryDirectory(dir=out) as temp:
            shared = Path(temp) / "inputs"
            options = ("--context", str(length), "--warmups", "0", "--repeats", "1")
            a = run(out, left, left, key, *options, "--save-inputs", shared)
            b = run(out, right, right, key, *options, "--replay-inputs", shared)
            if not a["serialized_input_sha256"] or a["serialized_input_sha256"] != b["serialized_input_sha256"]:
                raise ValueError(f"{name} replay inputs changed")
            if name == "comparator":
                for record in (a, b):
                    print(record["case"], sum(record["corrupted_by_tile"]), "corrupted outputs of 128")
        yield name, key, {"control": a, "variant": b}


def experiments(out, mode):
    if mode == "replays":
        yield from replays(out)
    if mode == "capacity":
        for length, schedules in ((2048, (("dense", 65536), ("streaming", 8192))),
                                  (4096, (("streaming", 16384),))):
            yield f"native-{length}", 0, {
                schedule: run(out, f"{length}-{schedule}", "native", 0, "--schedule", schedule,
                              "--context", str(length), "--entry-vregs", str(regs),
                              "--warmups", "0", "--repeats", "1")
                for schedule, regs in schedules
            }
    if mode in ("preliminary", "all"):
        for name, trial, control, variant in preliminary(out):
            yield name, trial, {"control": control, "variant": variant}
    for name, (control, variant, trials, _) in PAIRS.items():
        if mode != name and not (mode == "all" and name in ("maximum", "qk")):
            continue
        for trial in trials:
            order = (variant, control) if trial % 2 else (control, variant)
            records = {case: run(out, f"{name}-{case}-{trial}", case, trial) for case in order}
            yield name, trial, {"control": records[control], "variant": records[variant]}
    if mode in ("circuits", "all"):
        cases = dict(zip(CIRCUITS, ("direct-control", "combined", "self-fill")))
        # Six keys cover all six execution orders, each on one GPU.
        for trial, order in enumerate(permutations(CIRCUITS), start=4):
            yield "circuits", trial, {
                arm: run(out, f"key-{trial}-{arm}", cases[arm], trial) for arm in order
            }


def main(mode, out):
    if out.exists():
        sys.exit(f"{out} already exists. Choose a new output directory.")
    subprocess.run([sys.executable, "scripts/make_fixture.py", "--cerium",
                    os.environ["CERIUM_ROOT"], "--output", out / "prefix.npz"], check=True)
    rows = []
    with (out / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        for name, trial, records in experiments(out, mode):
            for field in ("gpu", "fixture_sha256"):
                if len({record[field] for record in records.values()}) != 1:
                    raise ValueError(f"{name} trial {trial} used a different {field}")
            if name in PAIRS:
                counts = tuple(record["vector_bootstrap_calls"] for record in records.values())
                if counts != PAIRS[name][3]:
                    raise ValueError(f"Unexpected bootstrap counts for {name} trial {trial}")
            for arm, r in records.items():
                row = measurement(name, trial, arm, r["median_seconds"], r["peak_device_mib"],
                                  r["vector_bootstrap_calls"], r["matched"]["relative_l2"],
                                  [h["relative_l2"] for h in r["matched_by_head"]],
                                  r["exact_softmax"]["relative_l2"], r["status"])
                writer.writerow(row)
                rows.append(row)
            file.flush()
    if mode not in ("capacity", "replays"):
        summarize(rows, out)
    print(f"Measurements saved to {out / 'summary.csv'}")
    if any(row["status"] == "fail" for row in rows):
        print("At least one measurement exceeded the 1% error limit.")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], Path(sys.argv[2]).resolve()))
