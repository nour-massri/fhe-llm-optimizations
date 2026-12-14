"""DFlash tokens per round vs block size, scored with the packed FHE round cost.

Under Perseus packing every block from 9 to 16 costs the same per layer (one
hidden ciphertext, 8 linear pairs, 4 MLP ciphertexts, 2 query chunks), so the
best FHE block in that range is the one with the most tokens per round; block 8
saves one query chunk of attention. The public Llama-3.1-8B
drafter was trained at block 10; DFlash's Table 8 shows a block-8 drafter lost
some τ at test block 16, so this measures before switching.

Greedy decoding is lossless, so every block size should emit the reference
block's text; ``same_output`` reports how often it does (bf16 verify numerics can
flip near-ties).

GPU, with ``pip install "dflash[local]" datasets``::

    python speculative-decoding/dflash_fhe/block_sweep.py --blocks 8,10,12,16 \
        --datasets gsm8k,humaneval --max-samples 40 --out results/block_sweep.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dflash_fhe.draft_block import full_block_rate, tokens_per_round  # noqa: E402
from dflash_fhe.geometry import (  # noqa: E402
    DFLASH_LLAMA_TRAIN_BLOCK,
    choose_block,
    dflash_llama31_drafter,
    perseus_sites,
    round_units,
)


def summarize(runs: list[dict], b: int, ref: int) -> dict:
    per_req = [tokens_per_round(r["acc"][b]) for r in runs if r["acc"][b]]
    pooled = [x for r in runs for x in r["acc"][b]]
    g = dflash_llama31_drafter(b)
    return {
        "block_size": b,
        "tokens_per_round": sum(per_req) / len(per_req),
        "tokens_per_round_pooled": tokens_per_round(pooled),
        "full_block_rate": full_block_rate(pooled, b),
        "histogram": [pooled.count(k) / len(pooled) for k in range(b + 1)],
        "rounds": len(pooled),
        "same_output": sum(r["ids"][b] == r["ids"][ref] for r in runs) / len(runs),
        "sites": perseus_sites(g),
        "round_units": round_units(g),
    }


def table(name: str, rows: list[dict], best: int) -> str:
    out = [f"\n{name}", "| b | tokens/round | full-block % | same output | packed units/token |",
           "| --- | --- | --- | --- | --- |"]
    for s in rows:
        mark = " *" if s["block_size"] == best else ""
        out.append(f"| {s['block_size']}{mark} | {s['tokens_per_round']:.3f} | {100 * s['full_block_rate']:.1f} "
                   f"| {100 * s['same_output']:.0f}% | {s['round_units'] / s['tokens_per_round']:.3f} |")
    return "\n".join(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--draft", default="z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat")
    ap.add_argument("--blocks", default="8,10,12,16")
    ap.add_argument("--datasets", default="gsm8k,humaneval")
    ap.add_argument("--max-samples", type=int, default=40)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", default="results/block_sweep.json")
    args = ap.parse_args(argv)

    import torch
    from dflash.benchmark import apply_chat_template, load_and_process_dataset, load_transformers_models, stop_token_ids
    from dflash.model import dflash_generate

    blocks = sorted({int(b) for b in args.blocks.split(",")})
    ref = DFLASH_LLAMA_TRAIN_BLOCK if DFLASH_LLAMA_TRAIN_BLOCK in blocks else blocks[0]
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    target, draft, tok = load_transformers_models(args.model, args.draft, device)
    stops = stop_token_ids(target, tok)
    print(f"draft trained block {draft.block_size}; sweeping {blocks}", flush=True)

    warm = tok.encode(apply_chat_template(tok, [{"role": "user", "content": "Hi"}], None),
                      return_tensors="pt", add_special_tokens=False).to(device)
    for b in blocks:
        dflash_generate(draft, target, warm, 16, None, block_size=b)

    report = {"model": args.model, "draft": args.draft, "trained_block": int(draft.block_size),
              "reference_block": ref, "max_new_tokens": args.max_new_tokens, "datasets": {}}
    for name in args.datasets.split(","):
        data = load_and_process_dataset(name)
        order = list(range(len(data)))
        random.Random(42).shuffle(order)
        runs = []
        t0 = time.time()
        for i in order[:args.max_samples]:
            text = apply_chat_template(tok, [{"role": "user", "content": data[i]["turns"][0]}], None)
            ids = tok.encode(text, return_tensors="pt", add_special_tokens=False).to(device)
            run = {"idx": i, "acc": {}, "ids": {}}
            for b in blocks:
                r = dflash_generate(draft, target, ids, args.max_new_tokens, stops, block_size=b, return_stats=True)
                run["acc"][b] = [int(x) for x in r.acceptance_lengths]
                run["ids"][b] = r.output_ids[0, r.num_input_tokens:].tolist()
            runs.append(run)
            print(f"{name} {len(runs)}/{args.max_samples} "
                  + " ".join(f"b{b}={tokens_per_round(run['acc'][b]):.2f}" for b in blocks)
                  + f" ({time.time() - t0:.0f}s)", flush=True)
        rows = [summarize(runs, b, ref) for b in blocks]
        best = choose_block({s["block_size"]: s["tokens_per_round"] for s in rows})
        report["datasets"][name] = {"blocks": rows, "best_block": best, "samples": len(runs),
                                    "per_sample": [{"idx": r["idx"], "acc": r["acc"]} for r in runs]}
        print(table(name, rows, best), flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
