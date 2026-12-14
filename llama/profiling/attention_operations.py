"""One shared attention schedule for isolated and full-model experiments."""


def evaluate(llama, q, k, v, normalizers, schedule, transform=None):
    blocks = len(q)
    scores, weights = {}, {}
    result = [None] * blocks

    def score_row(row):
        for tile in range(row + 1):
            for head in range(0, 16, 2):
                pair = llama.matmul_ct128x128_ct128x128_transpose(
                    q[row][head:head + 2], k[tile][head // 4], "attention",
                )
                for i in range(2):
                    scores[row, tile, head + i] = pair[i].modswitch().modswitch()

    def normalize_row(row):
        for head in range(0, 16, 2):
            if row == 0:
                pair = llama.softmax_128x128_vec(
                    scores[row, 0, head], scores[row, 0, head + 1], "attention",
                )
                weights[row, 0, head], weights[row, 0, head + 1] = pair
            elif hasattr(normalizers, "normalize"):
                outputs = normalizers.normalize(llama, row, scores, head)
                for tile, values in enumerate(outputs):
                    for i, value in enumerate(values):
                        weights[row, tile, head + i] = value
            else:
                arguments = {f"A{tile}_{i}": scores[row, tile, head + i]
                             for tile in range(row + 1) for i in range(2)}
                outputs = llama.CeriumFunctionCall(normalizers[row + 1], arguments)
                for tile in range(row + 1):
                    for i in range(2):
                        weights[row, tile, head + i] = outputs[f"S{tile}_{i}"]

    def output_row(row):
        attention = []
        for head in range(0, 16, 4):
            total = None
            for tile in range(row + 1):
                partial = llama.matmul_ct128x128_ct128x128(
                    [weights[row, tile, head + i] for i in range(4)],
                    v[tile][head // 4], "attention",
                )
                total = partial if total is None else [a + b for a, b in zip(total, partial)]
            attention.extend(total)
        result[row] = transform(row, attention) if transform else attention

    if schedule == "dense":
        for row in range(blocks):
            score_row(row)
        for row in range(blocks):
            normalize_row(row)
        for row in range(blocks):
            output_row(row)
    else:
        for row in range(blocks):
            score_row(row)
            normalize_row(row)
            output_row(row)
    return result
