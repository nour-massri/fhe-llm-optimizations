"""Encrypted QK packing trial for Cerium's two-head, 32K-slot tile layout."""


import numpy as np


SLOTS = 32768
Q_PREP = "qk_prepare_query"
K_PREP = "qk_prepare_key"
CORE = "qk_ordinary_pair"
SCORE_REAL = "qk_prepare_score_real"
SCORE_IMAG = "qk_prepare_score_imag"
SELF_SCORE = ("qk_prepare_score_self_anchor_real", "qk_prepare_score_self_anchor_imag")
ROW, HEAD, COL = np.indices((128, 2, 128))


def scales(primes):
    p = [int(value) for value in primes]
    native_output = (p[15] * p[14]) / 8
    q_input = p[8] * p[7] * p[6]
    k_input = p[8] * p[5] * p[4]
    prepared_k = k_input / p[6]
    masked_q = (q_input * p[7]) / (p[7] * p[6])
    ordinary = (masked_q * prepared_k) / p[5]
    return {
        "q": q_input, "k": k_input, "prepared_k": prepared_k,
        "ordinary": ordinary, "output": native_output,
        "score_mask": native_output * p[4] * p[3] / ordinary,
    }


def shift_options(kind):
    if kind == "skew":
        return ((ROW + COL) % 128 - COL).reshape(-1), 1, range(-128, 128, 16), SLOTS
    if kind == "transpose":
        return (COL - ROW).reshape(-1), 255, range(-128, 128, 16), SLOTS
    return COL.reshape(-1), 256, range(0, 128, 16), 128


def permutation(llama, value, name, kind, rescale):
    _, step, giants, period = shift_options(kind)
    masks = [
        (llama.PeriodicPlaintextInput(f"{name}_{g + b}", 28, value.level(), period)
         if period < SLOTS else llama.PlaintextInput(f"{name}_{g + b}", 28, value.level()))
        for g in giants for b in range(16)
    ]
    return llama.BsgsMultiplyAccumulate(
        value, masks, [step * b for b in range(16)], [step * g for g in giants], rescale,
    )


def permutation_inputs(name, kind, multiplier, scale, *, self_fill=False):
    shifts, step, giants, period = shift_options(kind)
    if self_fill:
        key = (ROW + COL) % 128
        shifts = (np.where(key <= ROW, key, ROW) - COL).reshape(-1)
    return {
        f"{name}_{g + b}": (np.roll(shifts == g + b, step * g)[:period] * multiplier, scale)
        for g in giants for b in range(16)
    }


def alternative_inputs(primes):
    raw = {}
    s = scales(primes)
    normalization = 1 / (80 * np.sqrt(128))
    for name, kind, factor, scale in (
        ("qskew", "skew", 1.0, primes[8]),
        ("ktrans", "transpose", 1.0, primes[8]),
        ("kdiag", "diag", 1.0, primes[7]),
        ("ssreal", "skew", normalization, s["score_mask"]),
        ("ssimag", "skew", 1j * normalization, s["score_mask"]),
    ):
        raw.update(permutation_inputs(name, kind, factor, scale))
    for i in range(128):
        left = np.arange(128) < 128 - i
        raw[f"qk_left_{i}"] = (left.astype(np.float64), primes[7])
        raw[f"qk_right_{i}"] = ((~left).astype(np.float64), primes[7])
    return raw


def emit_scores(llama, helpers, q, k, kind, copied_kv=False, self_fill=False):
    def call(name, **arguments):
        return llama.CeriumFunctionCall(helpers[name], arguments)

    if kind == "converted":
        k = [[call(K_PREP, A=value)["out"] for value in tile] for tile in k]
    for row, queries in enumerate(q):
        if kind == "converted":
            queries = [call(Q_PREP, A=value)["out"] for value in queries]
        for tile in range(row + 1):
            restores = SELF_SCORE if self_fill and tile == row else (SCORE_REAL, SCORE_IMAG)
            for head in range(0, 16, 2):
                key = (k[row] if copied_kv else k)[tile][head // 4]
                if kind == "baseline":
                    values = llama.matmul_ct128x128_ct128x128_transpose(queries[head:head + 2], key, "attention")
                    values = [value.modswitch().modswitch() for value in values]
                else:
                    pair = call(CORE, A0=queries[head], A1=queries[head + 1], D=key)
                    values = [call(name, A=pair[f"out{i}"])["out"]
                              for i, name in enumerate(restores)]
                for i, value in enumerate(values):
                    yield row, tile, head + i, value
