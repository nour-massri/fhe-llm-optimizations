"""Rebuild the report tables and optionally plot storage and operator costs."""

import argparse
import csv
import json
import math
from statistics import median
from pathlib import Path

from check_report import RESULTS, check_attention, check_profile


def load(name):
    return json.loads((RESULTS / name).read_text())


def check_preliminary(preliminary):
    setup = preliminary["setup"]
    protocol = preliminary["protocol"]
    assert protocol["timed_calls_per_arm"] == 1 and protocol["warmups"] == protocol["key"] == 0
    limit = protocol["relative_l2_limit"]
    assert limit == 0.01
    pairs = preliminary["pairs"]
    expected = {
        "query_tile_streaming": (("dense", "streaming"), (28129, 25055), (403.746, 403.562)),
        "shared_kv": (("copied", "shared"), (26121, 25057), (403.405, 403.488)),
        "fewer_qk_input_limbs": (("nine_limbs", "eight_limbs"), (25057, 25017), (403.807, 403.086)),
    }
    assert pairs.keys() == expected.keys()
    exact_errors = []
    for name, (arm_names, peaks, seconds) in expected.items():
        assert pairs[name]["arms"].keys() == set(arm_names)
        control, candidate = (pairs[name]["arms"][arm] for arm in arm_names)
        assert (control["peak_mib"], candidate["peak_mib"]) == peaks
        assert tuple(round(arm["seconds"], 3) for arm in (control, candidate)) == seconds
        for arm in (control, candidate):
            heads = arm["head_relative_l2"]
            assert len(heads) == setup["query_heads"] == 32
            assert all(0 <= error <= limit for error in [arm["matched_relative_l2"], *heads])
            assert arm["vector_bootstraps"] == 3600
            exact_errors.append(arm["exact_softmax_relative_l2"])
        print(f"{name.replace('_', ' ').capitalize()}: {control['peak_mib']:,} → {candidate['peak_mib']:,} MiB")
    assert (round(100 * min(exact_errors), 3), round(100 * max(exact_errors), 3)) == (2.499, 2.516)
    streaming = pairs["query_tile_streaming"]["arms"]
    dense, streamed = streaming["dense"], streaming["streaming"]
    assert dense["decrypted_sha256"] == streamed["decrypted_sha256"]
    tiles = setup["context"] // setup["tile_tokens"]
    assert (dense["live_logical_score_tiles"], streamed["live_logical_score_tiles"]) == (tiles * (tiles + 1) // 2, tiles)
    assert (dense["register_gib"], streamed["register_gib"]) == (6, 3)
    kv = pairs["shared_kv"]["arms"]
    copied, shared = kv["copied"], kv["shared"]
    assert (copied["kv_ciphertexts"], shared["kv_ciphertexts"]) == (288, 64)
    assert (copied["kv_coefficient_mib"], shared["kv_coefficient_mib"]) == (1368, 304)
    ingress = pairs["fewer_qk_input_limbs"]["arms"]
    nine, eight = ingress["nine_limbs"], ingress["eight_limbs"]
    for arm in (nine, eight):
        coefficients = 2 * setup["ring_degree"] * setup["bytes_per_residue"]
        calculated_mib = arm["qk_ciphertexts"] * arm["active_qk_input_limbs"] * coefficients / 2**20
        assert calculated_mib == arm["qk_coefficient_mib"]
    assert nine["qk_coefficient_mib"] - eight["qk_coefficient_mib"] == 80
    assert eight["rotation_key_mib"] - nine["rotation_key_mib"] == 41
    print("All six preliminary evaluations pass the global and every-head limits.")


def check_eligible(eligible):
    limit = eligible["relative_l2_limit"]
    assert limit == 0.01
    assert eligible["entry_bcus"] == 0
    assert eligible["first_tile_inverse_steps"] == 6
    assert eligible["later_tile_inverse_steps"] == {"combined18": 18, "eligible": 12, "streaming": 12}
    prior = eligible["prior_failed_self_fill"]
    assert prior["job"] == 32477352 and prior["status"] == "fail"
    assert prior["global_matched_relative_l2"] <= limit < prior["worst_head_relative_l2"]
    assert prior["failing_heads"] == [19]
    certificate = eligible["ideal_arithmetic_certificate"]
    assert certificate["sign"] == "f(f(g(g(x)))/1.1)"
    assert certificate["maximum_tiles"] == 16 and certificate["maximum_eligible_logit_diameter"] == 80
    assert certificate["native_mask_gain"] == 1
    assert round(certificate["maximum_denominator"], 6) == 69.516069
    assert 0 < certificate["maximum_relative_reciprocal_defect_after_12_steps"] <= 1.426e-7
    pairs = eligible["pairs"]
    assert [str(pair["job"]) for pair in pairs] == ["32689966", "32691717", "32691721", "32694842"]
    outcomes = []
    for trial, pair in enumerate(pairs):
        assert pair["trial"] == trial
        control, count = ("combined18", 2368) if trial < 3 else ("streaming", 3600)
        for name, calls in ((control, count), ("eligible", 2032)):
            arm = pair["arms"][name]
            matched = arm["matched"]
            assert len(matched["per_head"]) == 32
            assert all(0 <= error < math.inf for error in [matched["global"], *matched["per_head"]])
            assert matched["worst"] == max(matched["per_head"])
            assert matched["per_head"][matched["worst_index"]] == matched["worst"]
            exact = arm["exact_softmax"]
            assert len(exact["per_head"]) == 32
            assert exact["per_head"][exact["worst_index"]] == exact["worst"] == max(exact["per_head"])
            passes = max(matched["global"], matched["worst"]) <= limit
            assert arm["status"] == ("pass" if passes else "fail")
            assert arm["trial"] == trial and arm["vector_bootstraps"] == calls
            assert len(arm["seconds"]) == 1 and 0 < arm["seconds"][0] < math.inf
        assert pair["arms"][control]["status"] == "pass"
        outcomes.append(pair["arms"]["eligible"]["status"])
    assert outcomes == ["pass", "fail", "pass", "fail"]
    for trial in (1, 3):
        errors = pairs[trial]["arms"]["eligible"]["matched"]["per_head"]
        assert [i for i, error in enumerate(errors) if error > limit] == [19]


def check_combined(attention):
    pairs = attention["combined_pairs"]
    assert [pair["key"] for pair in pairs] == [0, 1, 2]
    limit = attention["combined_protocol"]["relative_l2_limit"]
    assert limit == 0.01 and attention["entry_bcus"]["combined"] == {"control": 128, "candidate": 0}
    for pair in pairs:
        for arm in ("baseline", "candidate"):
            heads = pair[f"{arm}_head_relative_l2"]
            assert len(heads) == 32
            assert all(0 <= error <= limit for error in [*heads, pair[f"{arm}_matched_relative_l2"]])
        assert (pair["baseline_peak_mib"], pair["candidate_peak_mib"]) == (25057, 23483)
    times = [median(pair[f"{arm}_seconds"] for pair in pairs) for arm in ("baseline", "candidate")]
    assert [round(t, 2) for t in times] == [403.82, 196.71]


def comparisons(preliminary, attention, eligible):
    for name, left, right in (("query_tile_streaming", "dense", "streaming"),
                              ("shared_kv", "copied", "shared"),
                              ("fewer_qk_input_limbs", "nine_limbs", "eight_limbs")):
        arms = preliminary["pairs"][name]["arms"]
        a, b = arms[left], arms[right]
        yield name, 0, a["seconds"], b["seconds"], a["peak_mib"], b["peak_mib"], "pass"

    assert [p["trial"] for p in attention["maximum_pairs"]] == [0, 2]
    for pair in attention["maximum_pairs"]:
        a, b = pair["original"], pair["reordered"]
        assert pair["same_gpu_uuid"]
        assert a["status"] == b["status"] == "passed_matched_circuit_gate"
        yield ("maximum", pair["trial"], a["median_seconds"], b["median_seconds"],
               a["peak_device_mib"], b["peak_device_mib"], "pass")

    qk = attention["ordinary_qk_pair"]
    a, b = qk["baseline"], qk["converted"]
    for arm in (a, b):
        assert arm["gate"] == "pass"
        assert max(arm["matched_relative_l2"], arm["worst_head_relative_l2"]) <= 0.01
    yield "qk", 0, a["median_seconds"], b["median_seconds"], a["peak_device_mib"], b["peak_device_mib"], "pass"

    for pair in attention["combined_pairs"]:
        yield ("combined", pair["key"], pair["baseline_seconds"], pair["candidate_seconds"],
               pair["baseline_peak_mib"], pair["candidate_peak_mib"], "pass")

    for pair in eligible["pairs"]:
        trial = pair["trial"]
        a = pair["arms"]["combined18" if trial < 3 else "streaming"]
        b = pair["arms"]["eligible"]
        yield ("self-fill" if trial < 3 else "direct", trial, a["seconds"][0], b["seconds"][0],
               a["peak_device_mib"], b["peak_device_mib"], b["status"])



def draw(path, preliminary, operators):
    import matplotlib.pyplot as plt

    figure, (attention, model) = plt.subplots(1, 2, figsize=(10, 4.2), layout="constrained")
    groups = [("query_tile_streaming", "Streamed scores", "dense", "streaming"),
              ("shared_kv", "Shared K/V", "copied", "shared"),
              ("fewer_qk_input_limbs", "Fewer Q/K limbs", "nine_limbs", "eight_limbs")]
    for index, (key, label, control, candidate) in enumerate(groups):
        arms = preliminary["pairs"][key]["arms"]
        attention.plot([arms[control]["peak_mib"], arms[candidate]["peak_mib"]],
                       [index, index], color="#146664")
        attention.scatter(arms[control]["peak_mib"], index, color="#c3914a", zorder=3,
                          label="Control" if index == 0 else None)
        attention.scatter(arms[candidate]["peak_mib"], index, color="#146664", zorder=3,
                          label="Variant" if index == 0 else None)
    attention.set(yticks=range(len(groups)), yticklabels=[group[1] for group in groups],
                  xlabel="Sampled peak memory (MiB)", title="Preliminary attention, 1,024 tokens")
    attention.set_xticks([25000, 26000, 27000, 28000], ["25,000", "26,000", "27,000", "28,000"])
    attention.margins(y=0.12)
    leaders = sorted(operators, key=lambda row: float(row["inclusive_gpu_seconds"]))[-3:]
    names = {"softmax_128x128_vec": "Softmax", "ffn_matmul_vw_1gpu": "FFN gate/up",
             "matmul_ct128x128_ct128x128_transpose": "Query–key scores"}
    labels = [names.get(row["namespace"], row["namespace"]) for row in leaders]
    own = [float(row["self_gpu_seconds"]) for row in leaders]
    refresh = [float(row["bootstrap_gpu_seconds"]) for row in leaders]
    model.barh(labels, own, label="Other kernels", color="#146664")
    model.barh(labels, refresh, left=own, label="Nested bootstraps", color="#c3914a")
    model.set(xlabel="Summed GPU-event time (s)", title="32 blocks, 128 tokens")
    for axis in (attention, model):
        axis.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2)
    figure.savefig(path)
    plt.close(figure)


def main():
    if not __debug__:
        raise SystemExit("Run without Python optimization to enable result checks.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", type=Path, help="Optional output PDF or PNG (requires matplotlib)")
    args = parser.parse_args()
    preliminary = load("preliminary.json")
    check_preliminary(preliminary)
    eligible = load("eligible.json")
    attention = load("attention.json")
    check_eligible(eligible)
    check_combined(attention)
    model = load("model.json")
    capacity = load("capacity.json")
    assert model["time"]["blocks"] == 32 and model["time"]["observed_stage_count"] == 8
    stages = model["memory"]["stages"]
    assert [stage["first_block"] for stage in stages] == list(range(0, 32, 4))
    for stage in stages:
        assert sum(stage[key] for key in ("ordinary_requested_bytes", "managed_weight_gpu_backing_bytes",
                   "cuda_execution_overhead_bytes")) == stage["compute_cuda_used_bytes"]
    assert max(stage["compute_cuda_used_bytes"] for stage in stages) == model["memory"]["peak_compute_checkpoint"]["compute_cuda_used_bytes"]
    assert sum(step["passed_1pct_gate"] for step in model["cache_steps"]) == 5
    old_short = [row for row in capacity["historical_contexts"] if row["scope"] == "attention" and row["context"] <= 1024]
    assert sum(row["trials"] - row["quality_failures"] for row in old_short) == 17
    assert sum(row["model_fidelity_unqualified"] for row in capacity["historical_contexts"]) == 8
    with (RESULTS / "operator-all32.csv").open() as source:
        operators = list(csv.DictReader(source))
    assert sum(int(row["bootstrap_calls"]) for row in operators) == model["time"]["bootstrap_calls"]
    assert math.isclose(sum(float(row["inclusive_gpu_seconds"]) for row in operators),
                        model["time"]["event_seconds"], rel_tol=1e-8)
    path = RESULTS.parent / "build/saved.csv"
    path.parent.mkdir(exist_ok=True)
    rows = list(comparisons(preliminary, attention, eligible))
    with path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["comparison", "trial", "control_s", "variant_s",
                         "control_peak_mib", "variant_peak_mib", "pair_status"])
        writer.writerows(rows)
    print(f"Verified {len(rows)} earlier pairs separately and wrote {path.name}.")
    out = path.parent / "report"
    out.mkdir(exist_ok=True)
    print("\nSections 3 and 4")
    check_profile(out, model, capacity, load("pipeline.json"), operators)
    check_attention(out, attention, preliminary, load("figure9.json"), load("replays.json"))
    print(f"Verified report tables in {out}")
    if args.plot:
        draw(args.plot, preliminary, operators)


if __name__ == "__main__":
    main()
