"""Freeze public scalar encodings so schedule comparisons use the same program."""

import math


def freeze(raw, compiled, names):
    scalars = set()
    for name in names:
        active = False
        for line in (compiled / name / "program_inputs").read_text().splitlines():
            if line.endswith("Stream:"):
                active = line == "Scalar Stream:"
            elif line == ";":
                active = False
            elif active and "|" in line:
                scalars.add(line.split("|")[1].strip().split(":")[0])
    changes = {}
    for name in sorted(scalars):
        value, scale = raw[name]
        coefficient = float(value) * float(scale)
        if not math.isfinite(coefficient):
            raise ValueError(f"Nonfinite public scalar coefficient: {name}")
        encoded = float(round(coefficient))
        # The native scalar encoder consumes value * scale. An integer with
        # scale one bypasses its independent stochastic rounding at setup.
        raw[name] = (encoded, 1.0)
        changes[name] = {"unrounded_coefficient": coefficient, "encoded_integer": encoded,
                         "rounding_delta": encoded - coefficient}
    return {"policy": "nearest integer public scalar encodings, fixed across schedules",
            "scope": "scalar encoding only; ciphertext/key generation unchanged", "coefficients": changes}
