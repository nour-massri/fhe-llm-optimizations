"""Fixed native helper set for global attention, avoiding per-length key duplication."""


def pair(llama, prefix, bits, level):
    return llama.MakeVector([llama.CiphertextArgument(f"{prefix}{i}", bits, level) for i in range(2)])


def outputs(llama, prefix, values):
    for i, value in enumerate(llama.BreakVector(values)):
        llama.FunctionOutput(f"{prefix}{i}", value)


class Normalizer:
    def __init__(self, llama, reordered_max=False, inverse_steps=12, alternate_merge=False):
        self.reordered_max = reordered_max
        self.alternate_merge = alternate_merge
        self.functions = {}
        max_helpers = ("refresh_scores", "within_max") if reordered_max else ("rowmax",)
        for kind in (*max_helpers, "merge_max", "exp_mask", "inverse", "apply"):
            llama.LlamaPlaintextInputs.clear()
            function = llama.CeriumFunction(f"attention_global_{kind}", 1, 0)
            self.functions[kind] = function
            with function:
                if kind in ("rowmax", "refresh_scores"):
                    a = llama.bootstrap(pair(llama, "A", 56, 2), "b35_2", 14)
                    a *= llama.PlaintextInput("QK_bs_scale_factor", 0, a.level(), scalar=True)
                    outputs(llama, "T", a)
                    if kind == "rowmax":
                        outputs(llama, "M", within_max(llama, a))
                elif kind == "within_max":
                    outputs(llama, "M", within_max(llama, pair(llama, "A", 56, 16)))
                elif kind == "merge_max":
                    x = llama.max_new_vec_short(pair(llama, "A", 56, 16), pair(llama, "B", 56, 16), 0)
                    x = llama.bootstrap(x, "b35_2", 14)
                    x *= llama.PlaintextInput("array_max_bootstrap_scale_factor", 0, x.level(), scalar=True)
                    outputs(llama, "M", x)
                elif kind == "exp_mask":
                    a, maximum = pair(llama, "A", 56, 16), pair(llama, "M", 56, 16)
                    maximum *= llama.PeriodicPlaintextInput("array_max2_eighty", 56, maximum.level(), 128)
                    for i in range(7):
                        maximum = maximum + (maximum << 2 ** i)
                    maximum = maximum.doubleRescale()
                    a *= llama.PlaintextInput("softmax_80", 56, a.level(), scalar=True)
                    a = a.doubleRescale() - maximum
                    e = llama.exp_vec(a, 12)
                    mask = llama.CiphertextArgument("mask", 56, e.level())
                    e = (e * mask).relinearize()
                    outputs(llama, "E", e)
                elif kind == "inverse":
                    total = pair(llama, "E", 112, 12)
                    for i in range(7):
                        total = total + (total >> 2 ** i)
                    total = total.rescale()
                    total *= llama.MakePeriodicVectorRealImaginary("softmax_one", 56, total.level(), 128)
                    for i in range(7):
                        total = total + (total << 2 ** i)
                    total = total.doubleRescale().rescale()
                    total = llama.bootstrap(total, "b35_2", 12)
                    total *= llama.PlaintextInput("softmax_sum_sf", 0, total.level(), scalar=True)
                    from native_inverse import build
                    inverse = llama.MakeVector([build(llama, x, inverse_steps) for x in llama.BreakVector(total)])
                    outputs(llama, "I", (inverse * inverse).relinearize().doubleRescale())
                else:
                    e = pair(llama, "E", 112, 12).doubleRescale()
                    inverse = pair(llama, "I", 56, 10)
                    outputs(llama, "S", (e * inverse).relinearize().rescale())

    def call(self, llama, name, **pairs):
        arguments = {}
        for prefix, values in pairs.items():
            if prefix == "mask":
                arguments[prefix] = values
            else:
                arguments.update({f"{prefix}{i}": value for i, value in enumerate(values)})
        return llama.CeriumFunctionCall(self.functions[name], arguments)

    def normalize(self, llama, row, scores, head):
        count = row + 1

        rows, maxima = [], []
        for tile in range(count):
            inputs = [scores[row, tile, head + i] for i in range(2)]
            helper = "refresh_scores" if self.reordered_max else "rowmax"
            result = self.call(llama, helper, A=inputs)
            rows.append([result[f"T{i}"] for i in range(2)])
            if not self.reordered_max:
                maxima.append([result[f"M{i}"] for i in range(2)])
        if self.reordered_max:
            maxima = rows
        depth = 0
        while len(maxima) > 1:
            reduced = []
            for i in range(0, len(maxima) - 1, 2):
                left, right = maxima[i:i + 2]
                if self.alternate_merge and depth % 2:
                    left, right = right, left
                result = self.call(llama, "merge_max", A=left, B=right)
                reduced.append([result[f"M{j}"] for j in range(2)])
            if len(maxima) % 2:
                reduced.append(maxima[-1])
            maxima = reduced
            depth += 1
        maximum = maxima[0]
        if self.reordered_max:
            result = self.call(llama, "within_max", A=maximum)
            maximum = [result[f"M{i}"] for i in range(2)]
        exponentials = []
        for tile, a in enumerate(rows):
            mask_name = f"att_mask_{count}" if tile == row else f"att_mask_full_{count}"
            mask = llama.getCiphertextInput(mask_name, 56, 12)
            result = self.call(llama, "exp_mask", A=a, M=maximum, mask=mask)
            exponentials.append([result[f"E{i}"] for i in range(2)])
        total = exponentials[0]
        for values in exponentials[1:]:
            total = [a + b for a, b in zip(total, values)]
        inverse = self.call(llama, "inverse", E=total)
        result = []
        for e in exponentials:
            normalized = self.call(llama, "apply", E=e, I=[inverse[f"I{i}"] for i in range(2)])
            result.append([normalized[f"S{i}"] for i in range(2)])
        return result


def within_max(llama, x):
    for i in range(7):
        shifted = llama.MakeVector([v.rotate2(-(2 ** i)) for v in llama.BreakVector(x)])
        x = llama.max_new_vec_short(shifted, x, i)
        x = llama.bootstrap(x, "b35_2", 14)
        x *= llama.PlaintextInput("array_max_bootstrap_scale_factor", 0, x.level(), scalar=True)
    return x
