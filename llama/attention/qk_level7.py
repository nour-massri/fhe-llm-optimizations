"""Use the native ordinary-multiply operand level while preserving projected inputs."""


import qk_circuit as base


def scales(primes):
    p = [int(value) for value in primes]
    values = base.scales(p)
    values["prepared_k"] = values["k"]
    values["ordinary"] = values["q"] * values["k"] / (p[6] * p[5])
    values["score_mask"] = values["output"] * p[4] * p[3] * p[2] / values["ordinary"]
    return values


def build_helpers(llama, self_fill=False):
    helpers = {}
    for name, mask, kind in ((base.Q_PREP, "qskew", "skew"), (base.K_PREP, "ktrans", "transpose")):
        helpers[name] = llama.CeriumFunction(name, 1, 0)
        with helpers[name]:
            val = llama.CiphertextArgument("A", 84, 9)
            val = base.permutation(llama, val, mask, kind, 1)
            if name == base.K_PREP:
                val = base.permutation(llama, val, "kdiag", "diag", 1)
            llama.FunctionOutput("out", val)
    helpers[base.CORE] = llama.CeriumFunction(base.CORE, 1, 0)
    with helpers[base.CORE]:
        queries = [llama.CiphertextArgument(f"A{i}", 84, 8) for i in range(2)]
        diagonal = llama.CiphertextArgument("D", 84, 7)
        diag_bs = llama.MakeVector(llama.HoistedRotate(diagonal, [256 * b for b in range(8)]))
        left = [llama.PeriodicPlaintextInput(f"qk_left_{i}", 28, 8, 128) for i in range(128)]
        right = [llama.PeriodicPlaintextInput(f"qk_right_{i}", 28, 8, 128) for i in range(128)]
        for n, query in enumerate(queries):
            giants = llama.HoistedRotate(query, [(8 - 2048) * g for g in range(16)])
            subtotals = []
            for g, rotated in enumerate(giants):
                l = llama.MakeVector(llama.HoistedRotate(rotated, list(range(8))))
                r = llama.MakeVector(llama.HoistedRotate(rotated, list(range(-128, -120))))
                masks = slice(8 * g, 8 * g + 8)
                selected = l * llama.MakeVector(left[masks]) + r * llama.MakeVector(right[masks])
                products = llama.BreakVector(selected.rescale() * diag_bs)
                subtotal = products[0]
                for product in products[1:]:
                    subtotal += product
                subtotals.append(subtotal)
            subtotals = llama.BreakVector(llama.MakeVector(subtotals).relinearize())
            result = llama.RotateAccumulateMany(subtotals, [2048 * g for g in range(16)])
            llama.FunctionOutput(f"out{n}", result.rescale().rescale())
    restores = [(base.SCORE_REAL, "ssreal"), (base.SCORE_IMAG, "ssimag")]
    if self_fill:
        restores.extend(zip(base.SELF_SCORE, ("ssanchorselfreal", "ssanchorselfimag")))
    for name, prefix in restores:
        helpers[name] = llama.CeriumFunction(name, 1, 0)
        with helpers[name]:
            value = llama.CiphertextArgument("A", 112, 5)
            value = base.permutation(llama, value, prefix, "skew", 1)
            value = value.rescale().rescale()
            if name in base.SELF_SCORE and (value.scale(), value.level()) != (56, 2):
                raise ValueError("Unexpected diagonal score restore ABI")
            llama.FunctionOutput("out", value)
    return helpers
