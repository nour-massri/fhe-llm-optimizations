"""Export the full-model timing split from saved or newly measured stages."""

from pathlib import Path
import json
import sys

from report import write_csv


def pipeline(measurements):
    rows = []
    for data in measurements:
        report, = data["stage_reports"]
        stages = report["stages"]
        if [s["first_block"] for s in stages] != list(range(0, 32, 4)) or report["client_decryptions_inside_stack"]:
            raise ValueError("Expected eight encrypted stages of four blocks")
        total, = data["online_first_logit_seconds"]
        load = report["public_weight_load_seconds"]
        compute = report["encrypted_compute_seconds"]
        prepare = sum(s["program_prepare_seconds"] for s in stages)
        rows.append(dict(context=data["context"], schedule=data["schedule"],
                         online_first_logit_seconds=total, encrypted_compute_seconds=compute,
                         public_encoded_weight_staging_seconds=load, program_prepare_seconds=prepare,
                         other_online_seconds=total - load - compute - prepare,
                         peak_gib=data["peak_device_mib"] / 1024))
    return rows


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    files = sorted(folder.glob("context-*/measurement.json"))
    rows = pipeline(json.loads(p.read_text()) for p in files)
    if {(r["context"], r["schedule"]) for r in rows} != {(128, "dense"), (1024, "dense"), (1024, "streaming")}:
        sys.exit("Missing a full-model measurement")
    write_csv(folder / "profile.csv", rows)
    for path in files:
        checks = json.loads(path.read_text())["quality_checks"]
        print(path.parent.name, "hidden-state error vs FP64 circuit:",
              checks["hidden_vs_fp64_circuit"]["relative_l2"])
