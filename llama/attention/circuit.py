"""Compile real-input native or level-7 QK in dense and streaming prefill callers."""

from inspect import getsource
from itertools import islice
from preliminary import trim_qk_source
from qk_circuit import emit_scores
from qk_level7 import build_helpers


def normalize_row(llama, normalizer, row, scores):
    weights = {}
    for head in range(0, 16, 2):
        if row == 0:
            pairs = [llama.softmax_128x128_vec(scores[0, 0, head], scores[0, 0, head + 1], "attention")]
        else:
            pairs = normalizer.normalize(llama, row, scores, head)
        for tile, values in enumerate(pairs):
            for i, value in enumerate(values):
                weights[tile, head + i] = value
    return weights


def finish_row(llama, row, weights, v):
    outputs = []
    for head in range(0, 16, 4):
        total = None
        for tile in range(row + 1):
            partial = llama.matmul_ct128x128_ct128x128(
                [weights[tile, head + i] for i in range(4)], v[tile][head // 4], "attention",
            )
            total = partial if total is None else [a + b for a, b in zip(total, partial)]
        outputs.extend(total)
    return outputs


def build(llama, args):
    from reordered_softmax import Normalizer

    llama.configureBootstrapLVL(52)
    program = llama.CeriumProgram("qk_prefill_general", rns_bit_size=28, num_gpus=1)
    entry_name = "prefill_attention"
    with program:
        llama.bootstrap_32K_35lvl_t1_vec_function()
        llama.softmax_128x128_vec_function()
        normalizer = None
        if args.blocks > 1:
            normalizer = Normalizer(llama, args.reordered_max, args.inverse_steps,
                                    alternate_merge=args.self_fill)
        llama.LlamaPlaintextInputs.clear()
        llama.matmul_ct128x128_ct128x128_function()
        if args.qk == "converted":
            helpers = build_helpers(llama, self_fill=args.self_fill)
        else:
            llama.LlamaPlaintextInputs.clear()
            qk = llama.matmul_ct128x128_ct128x128_transpose_function
            if args.trimmed_qk:
                source = trim_qk_source(getsource(qk))
                name = qk.__name__
                try:
                    exec(compile(source, "<eight-limb native QK>", "exec"), vars(llama))
                    getattr(llama, name)("attention")
                finally:
                    setattr(llama, name, qk)
            else:
                qk("attention")
            helpers = {}
        entry = llama.CeriumFunction(entry_name, 1, 0)
        with entry:
            bits, limbs = (56, 8) if args.trimmed_qk else (84, 9)
            q = [[llama.CiphertextInput(f"Q{t}_{i}", bits, limbs) for i in range(16)]
                 for t in range(args.blocks)]

            def kv(kind, scale, level, tile, suffix=""):
                return [llama.CiphertextInput(f"{kind}{tile}_{i}{suffix}", scale, level)
                        for i in range(4)]

            if args.copied_kv:
                k = [[kv("K", bits, limbs, tile, f"_for{row}") for tile in range(row + 1)]
                     for row in range(args.blocks)]
                v = [[kv("V", 84, 10, tile, f"_for{row}") for tile in range(row + 1)]
                     for row in range(args.blocks)]
            else:
                k = [kv("K", bits, limbs, tile) for tile in range(args.blocks)]
                v = [kv("V", 84, 10, tile) for tile in range(args.blocks)]
            stream = emit_scores(llama, helpers, q, k, args.qk, args.copied_kv, args.self_fill)
            score_rows = (
                (row, {(r, tile, head): value for r, tile, head, value
                       in islice(stream, (row + 1) * 16)})
                for row in range(args.blocks)
            )
            if args.schedule == "dense":
                dense_scores = list(score_rows)
                weights = [normalize_row(llama, normalizer, row, scores) for row, scores in dense_scores]
                rows = ((row, finish_row(llama, row, values, v[row] if args.copied_kv else v)) for row, values in enumerate(weights))
            else:
                rows = ((row, finish_row(llama, row, normalize_row(llama, normalizer, row, scores),
                                         v[row] if args.copied_kv else v))
                        for row, scores in score_rows)
            if args.qk == "baseline":
                # Match the original native caller's deferred Output nodes.
                rows = list(rows)
            for row, outputs in rows:
                for i, value in enumerate(outputs):
                    llama.Output(f"out{row}_{i}", value)
    return program, entry_name
