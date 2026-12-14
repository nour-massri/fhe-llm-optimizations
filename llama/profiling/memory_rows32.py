"""Reconcile declared CUDA payloads to the same-instant allocator ledger."""
from ast import literal_eval
from collections import Counter
import csv
import json
import sys
from pathlib import Path

HERE = Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).resolve().parent/"evidence"
PILOT = Path(sys.argv[1])/"compiled"
RNS_BYTES = 65536 * 4
key_names = {"0":"Multiplication/relinearization keys", "1":"Rotation keys",
             "2":"Conjugation keys", "3":"Bootstrap keys", "4":"Ephemeral keys", "5":"Bootstrap keys", "6":"Inverse rotation keys"}
players = Counter()
per_function = []
for file in sorted(PILOT.glob("*/inputs0")):
    category = Counter()
    for line in file.read_text().splitlines():
        if line.endswith("Stream:"):
            stream = line
        elif line == ";":
            stream = None
        elif stream is not None:
            term, desc, bases = (item.strip() for item in line.split("|"))
            limbs = len(literal_eval(bases))
            if stream == "Input Stream:":
                if term.startswith("p"):
                    size = 4 * max(32, 2*int(desc.split(":")[2]))
                    label = "Plaintext constants"
                elif term.startswith("k"):
                    size = RNS_BYTES
                    label = key_names[desc.split(":")[1]]
                elif term.startswith("s"):
                    continue
                else:
                    assert desc.endswith((":c0", ":c1")), (line, file)
                    size = RNS_BYTES
                    label = "Program ciphertext inputs"
            elif stream in ("Function Input Stream:", "Function Output Stream:"):
                assert desc.endswith((":c0", ":c1")), (line, file)
                label = "Function argument ciphertext buffers" if stream.startswith("Function Input") else "Function return ciphertext buffers"
                size = RNS_BYTES
            else:
                continue
            category[label] += limbs*size
    players.update(category)
    per_function.extend({"namespace":file.parent.name, "category":name, "bytes":value, "gib":value/2**30}
                        for name,value in category.items())

audit = json.loads((HERE/"memory32-summary.json").read_text())
assert audit["observed_blocks"] == 32 and audit["observed_stage_count"] == 8
compute = audit["peak_compute_checkpoint"]
device = compute["compute_live_requests"]["device"]
# The compiled input layout is fixed across distinct weight stages. Require
# its directly allocated pool sizes to match every observed stage.
for stage in audit["stages"]:
    assert stage["compute_live_requests"]["device"] == device
combined = device["input_pools_keys_constants_and_ciphertexts"]
print("Input descriptor bytes", sum(players.values()), "vs ledger", combined)
print(players)
device_peak = compute["compute_cuda_used_bytes"]
device_total = sum(device.values())
rows = [{"category":name, "bytes":value, "gib":value/2**30, "share_of_peak": value/device_peak,
         "basis":"Descriptor payload reconciled against intercepted direct CUDA calls"}
        for name,value in players.most_common()]
difference = combined - sum(players.values())
# One 64-bit remapable base-pointer cell accompanies each compiled function.
assert difference == 8 * len(list(PILOT.glob("*/inputs0"))), difference
rows.append({"category":"Other bytes in input allocation stacks", "bytes":difference, "gib":difference/2**30,
             "share_of_peak":difference/device_peak, "basis":"Difference between ledger stack group and descriptor totals"})
for name,value in device.items():
    if name != "input_pools_keys_constants_and_ciphertexts":
        rows.append({"category":name.replace("_"," "), "bytes":value, "gib":value/2**30,
                     "share_of_peak": value/device_peak, "basis":"Intercepted native CUDA backing allocations at peak"})
for label,key in (("Managed weight GPU backing","managed_weight_gpu_backing_bytes"),
                  ("CUDA execution overhead","cuda_execution_overhead_bytes")):
    value=compute[key]
    rows.append({"category":label,"bytes":value,"gib":value/2**30,
                 "share_of_peak":value/device_peak,
                 "basis":"Controlled same-stage teardown attribution; managed backing is not exact live page residency"})
assert sum(row["bytes"] for row in rows)==device_peak
for name,data in (("memory-at-prefill-peak.csv", rows),("input-memory-by-function.csv",per_function)):
    with (HERE/name).open("w") as f:
        writer=csv.DictWriter(f,fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
