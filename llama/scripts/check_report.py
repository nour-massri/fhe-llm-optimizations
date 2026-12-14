"""Verify and export Sections 3 and 4 using the archived measurements."""

import csv
from itertools import permutations
import math
from pathlib import Path

from report import CIRCUITS, saved_measurements, summarize, write_csv

RESULTS = Path(__file__).resolve().parents[1] / "results"


def check_profile(out, model, capacity, pipeline, operators):
    trace = model["time"]
    assert (round(trace["event_seconds"], 2), round(trace["active_union_seconds"], 2)) == (1002.32, 947.97)
    assert trace["bootstrap_calls"] == 5888
    softmax = next(r for r in operators if r["namespace"] == "softmax_128x128_vec")
    assert int(softmax["bootstrap_calls"]) == 4096
    with (RESULTS / "softmax-phases-all32.csv").open() as file:
        phases = list(csv.DictReader(file))
    assert sum(int(r["bootstrap_calls"]) for r in phases) == 4096
    assert math.isclose(sum(float(r["inclusive_gpu_seconds"]) for r in phases),
                        float(softmax["inclusive_gpu_seconds"]), rel_tol=1e-8)
    with (RESULTS / "memory-at-prefill-peak.csv").open() as file:
        memory = {r["category"]: int(r["bytes"]) for r in csv.DictReader(file)}
    assert sum(memory.values()) == model["memory"]["peak_compute_checkpoint"]["compute_cuda_used_bytes"]
    owners = (memory["Rotation keys"] + memory["Inverse rotation keys"],
              memory["Managed weight GPU backing"], memory["basis conversion workspace"])
    assert [round(size / 2**30, 2) for size in owners] == [13.09, 9.80, 8.75]
    assert round(sum(owners) / 2**30, 1) == 31.6
    print(f"Three largest owners: {sum(owners) / 2**30:.1f} GiB.")
    contexts = {(r["scope"], r["context"], r["schedule"]): r for r in capacity["historical_contexts"]}
    rows = []
    for record in pipeline:
        length, schedule = int(record["context"]), record["schedule"]
        saved = contexts["model", length, schedule]
        total = float(record["online_first_logit_seconds"])
        assert saved["model_fidelity_unqualified"] and math.isclose(total, saved["median_seconds"])
        assert math.isclose(total, sum(float(v) for k, v in record.items()
                                       if k.endswith("_seconds") and k != "online_first_logit_seconds"))
        assert round(saved["peak_gib"], 2) == 44.39
        rows.append(dict(record, peak_gib=saved["peak_gib"]))
    dense = {int(r["context"]): r for r in rows if r["schedule"] == "dense"}
    assert [round(float(dense[n]["online_first_logit_seconds"]), 2) for n in (128, 1024)] == [3209.50, 20270.22]
    assert len(rows) == 8
    assert {(int(r["context"]), r["schedule"]) for r in rows} == {
        (n, schedule) for n in (128, 256, 512, 1024) for schedule in ("dense", "streaming")
    }
    write_csv(out / "profile.csv", rows)
    print("32 blocks: 1,002.32 s summed GPU events, 947.97 s active, 44.39 GiB peak.")
    oom = {(r["scope"], r["context"], r["schedule"]) for r in capacity["failed_executions"]
           if r["status"] == "gpu_oom"}
    assert {("attention", 4096, "dense"), ("model", 1536, "dense"), ("model", 1536, "streaming")} <= oom
    assert ("attention", 4096, "streaming") in contexts
    dense_peak, stream_peak = [contexts["attention", 2048, k]["peak_gib"] for k in ("dense", "streaming")]
    assert round(100 * (1 - stream_peak / dense_peak)) == 33
    print(f"Isolated attention at 2,048 tokens: {dense_peak:.2f} → {stream_peak:.2f} GiB.")


def check_attention(out, attention, preliminary, figure, replays):
    dense = attention["native_profile"]["dense"]["trace"]
    kernels = dense["kernel_seconds_by_namespace"]
    main = kernels["bootstrap_32K_35lvl_t1_vec"] + kernels["matmul_ct128x128_ct128x128_transpose"]
    assert round(100 * main / dense["sum_device_event_seconds"], 1) == 81.1
    converted = attention["combined_profile"]["trace"]["kernel_seconds_by_namespace"]
    assert round(sum(v for name, v in converted.items() if name.startswith("qk_prepare_")), 3) == 1.397
    assert round(converted["qk_ordinary_pair"], 3) == 44.909
    assert attention["entry_bcus"]["maximum_order"] == {"control": 128, "candidate": 128}

    rows = list(saved_measurements(preliminary, figure))
    assert len(rows) == 34 and figure["context"] == 1024
    circuits = [r for r in rows if r["comparison"] == "circuits"]
    order = {(r["trial"], r["arm"]): r["position"] for r in figure["measurements"]
             if r["comparison"] == "circuits"}
    assert order == {(key, arm): i for key, arms in enumerate(permutations(CIRCUITS), start=4)
                     for i, arm in enumerate(arms, start=1)}
    for r in circuits:
        assert (r["status"] == "pass") == (r["trial"] in (6, 7, 8))
        if r["status"] == "fail":
            assert r["relative_l2"] > 0.01
    assert all(r["status"] == "pass" for r in rows if r["comparison"] != "circuits")
    stages, contrasts = summarize(rows, out)
    assert [r["keys"] for r in stages] == ["0", "0", "0 2", "6 7 8", "6 7 8"]
    assert [round(r["seconds"], 2) for r in stages] == [403.75, 403.56, 318.37, 196.55, 180.11]
    assert [r["peak_mib"] for r in stages] == [28129, 25055, 25191, 23483, 24021]
    assert [round(r["max_head_pct"], 3) for r in stages] == [0.183, 0.183, 0.877, 0.732, 0.542]
    assert [round(r["max_global_pct"], 3) for r in stages] == [0.101, 0.101, 0.151, 0.139, 0.110]
    assert [round(r["median_exact_pct"], 3) for r in stages] == [2.502, 2.502, 2.456, 2.461, 2.403]
    control, = [r for r in contrasts if r["control"] == "streamed"]
    assert (round(control["control_s"], 2), control["control_mib"]) == (403.37, 21471)
    qk, = [r for r in contrasts if r["comparison"] == "qk"]
    assert qk["keys"] == "0 6 7" and round(qk["time_change_pct"], 1) == -30.2
    assert round(qk["peak_change_pct"], 1) == 8.7
    assert round(stages[-1]["time_change_pct"], 1) == -8.4 and round(stages[-1]["peak_change_pct"], 1) == 2.3
    write_csv(out / "summary.csv", rows)

    assert replays["fixture_sha256"] == figure["fixture_sha256"]
    lift = replays["bootstrap"]["matched_relative_l2"]
    assert [round(100 * lift[k], 3) for k in ("native", "centered")] == [11.322, 0.307]
    replay = replays["comparator"]
    for arm, count in (("original", 120), ("nearest", 4)):
        record = replay[arm]
        assert len(record["corrupted_by_tile"]) * replay["outputs_per_tile"] == 128
        assert sum(record["corrupted_by_tile"]) == count
        assert record["relative_l2"] > 0.01 and record["status"] == "fail"
    print("Comparator replay on key 5: 120 → 4 corrupted outputs of 128. Both failed.")
