"""Why does DFlash at block 16 emit different greedy text than at block 10?

Greedy speculative decoding commits only the target's own argmax tokens, so the
text can change with the block size only if the target's logits for a position
change with how many tokens one verify forward carries. Three checks:

1. rows: the target's linears and its cached verify forward on ``k`` tokens,
   ``k = 1..16``; which ``k`` give bitwise-identical logits for the same rows.
2. trace: the first token where block ``b`` leaves plain greedy (block 1), and
   the target's logit gap between the two competing tokens there.
3. backend: blocks 1 / 10 / 16 again with the SDPA math kernel, and in fp32.

GPU, with ``pip install "dflash[local]" datasets``::

    python speculative-decoding/dflash_fhe/diverge_probe.py --out results/diverge_probe.json
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def first_diff(a, b):
    """First index where token lists differ (``None`` if identical)."""
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def bitwise_classes(rows: dict, equal) -> list[list]:
    """Group keys whose values are bitwise equal, in key order."""
    classes: list[list] = []
    for k in rows:
        for c in classes:
            if equal(rows[c[0]], rows[k]):
                c.append(k)
                break
        else:
            classes.append([k])
    return classes


def summarize_trace(records: list[dict], b: int, near: float) -> dict:
    divs = [r["div"][b] for r in records]
    hits = [d for d in divs if d["at"] is not None]
    gaps = [abs(d["gap"]) for d in hits if "gap" in d]
    return {
        "same_as_greedy": 1 - len(hits) / len(divs),
        "diverged": len(hits),
        "median_first_diff": statistics.median(d["at"] for d in hits) if hits else None,
        "median_abs_gap": statistics.median(gaps) if gaps else None,
        "max_abs_gap": max(gaps) if gaps else None,
        f"frac_gap_below_{near}": sum(g < near for g in gaps) / len(gaps) if gaps else None,
        "block_token_in_top2": (sum(d["block_tok"] in d["top2"] for d in hits if "top2" in d) / len(gaps)
                                if gaps else None),
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--draft", default="z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat")
    ap.add_argument("--datasets", default="gsm8k,mt-bench")
    ap.add_argument("--trace-samples", type=int, default=20)
    ap.add_argument("--trace-blocks", default="1,10,12,16")
    ap.add_argument("--backend-dataset", default="mt-bench")
    ap.add_argument("--backend-samples", type=int, default=10)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--near", type=float, default=0.25, help="logit gap counted as a near-tie (2 bf16 ulps at 16-32)")
    ap.add_argument("--out", default="results/diverge_probe.json")
    args = ap.parse_args(argv)

    import torch
    from dflash.benchmark import apply_chat_template, load_and_process_dataset, load_transformers_models, stop_token_ids
    from dflash.model import _make_cache, dflash_generate
    from torch.nn.attention import SDPBackend, sdpa_kernel

    torch.manual_seed(0)
    device = torch.device("cuda:0")
    target, draft, tok = load_transformers_models(args.model, args.draft, device)
    stops = stop_token_ids(target, tok)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {"model": args.model, "draft": args.draft, "gpu": torch.cuda.get_device_name(0),
              "torch": torch.__version__, "max_new_tokens": args.max_new_tokens}

    def save():
        out.write_text(json.dumps(report, indent=1))

    def prompts(name, n):
        data = load_and_process_dataset(name)
        order = list(range(len(data)))
        random.Random(42).shuffle(order)
        for i in order[:n]:
            text = apply_chat_template(tok, [{"role": "user", "content": data[i]["turns"][0]}], None)
            yield i, tok.encode(text, return_tensors="pt", add_special_tokens=False).to(device)

    def generate(ids, b, max_new=None):
        r = dflash_generate(draft, target, ids, max_new or args.max_new_tokens, stops, block_size=b,
                            return_stats=True)
        return r.output_ids[0, r.num_input_tokens:].tolist()

    ks = list(range(1, 17))

    # 1. rows
    @torch.inference_mode()
    def linear_rows():
        layer = target.model.layers[0]
        mods = {"q_proj": layer.self_attn.q_proj, "o_proj": layer.self_attn.o_proj,
                "gate_proj": layer.mlp.gate_proj, "down_proj": layer.mlp.down_proj, "lm_head": target.lm_head}
        res = {}
        for name, m in mods.items():
            X = torch.randn(max(ks), m.in_features, device=device, dtype=m.weight.dtype)
            rows = {k: m(X[:k])[0] for k in ks}
            classes = bitwise_classes(rows, torch.equal)
            spread = max(float((rows[c[0]] - rows[1]).abs().max()) for c in classes)
            res[name] = {"classes": classes, "max_abs_diff_vs_k1": spread}
        return res

    @torch.inference_mode()
    def verify_rows(ids, cont):
        n = ids.shape[1]
        pos = torch.arange(n + max(ks), device=device)[None]
        cache = _make_cache(target.config)
        target(ids, position_ids=pos[:, :n], past_key_values=cache, use_cache=True, logits_to_keep=1)
        rows = {}
        for k in ks:
            o = target(cont[:, :k], position_ids=pos[:, n:n + k], past_key_values=cache, use_cache=True)
            rows[k] = o.logits[0, 0].float()
            cache.crop(n)
        classes = bitwise_classes(rows, torch.equal)
        return {"classes": classes,
                "max_abs_diff_vs_k1": max(float((rows[c[0]] - rows[1]).abs().max()) for c in classes),
                "argmax_agree": len({int(r.argmax()) for r in rows.values()}) == 1}

    t0 = time.time()
    report["linear_rows"] = linear_rows()
    for name, r in report["linear_rows"].items():
        print(f"[rows] {name:9s} k-classes {r['classes']} max|diff| {r['max_abs_diff_vs_k1']:.4g}", flush=True)
    vr = {"sdpa_default": [], "sdpa_math": []}
    for i, ids in prompts("gsm8k", 4):
        cont = torch.tensor([generate(ids, 1, max(ks))[:max(ks)]], device=device)
        if cont.shape[1] < max(ks):
            continue
        vr["sdpa_default"].append(verify_rows(ids, cont))
        with sdpa_kernel(SDPBackend.MATH):
            vr["sdpa_math"].append(verify_rows(ids, cont))
    report["verify_rows"] = vr
    for kind, rs in vr.items():
        for r in rs:
            print(f"[rows] verify {kind:12s} k-classes {r['classes']} max|diff| {r['max_abs_diff_vs_k1']:.4g} "
                  f"argmax agree {r['argmax_agree']}", flush=True)
    save()
    print(f"[rows] done ({time.time() - t0:.0f}s)", flush=True)

    # 2. trace
    blocks = [int(b) for b in args.trace_blocks.split(",")]
    assert blocks[0] == 1, "trace compares against plain greedy: first block must be 1"
    report["trace"] = {}
    for name in args.datasets.split(","):
        records = []
        for i, ids in prompts(name, args.trace_samples):
            toks = {b: generate(ids, b) for b in blocks}
            rec = {"idx": i, "len": len(toks[1]), "div": {}, "vs_b10": {}}
            for b in blocks[1:]:
                j = first_diff(toks[1], toks[b])
                d = {"at": j}
                if j is not None and j < min(len(toks[1]), len(toks[b])):
                    prefix = torch.cat([ids, torch.tensor([toks[1][:j]], device=device, dtype=ids.dtype)], 1)
                    with torch.inference_mode():
                        logits = target(prefix, logits_to_keep=1).logits[0, -1].float()
                    d.update(greedy_tok=toks[1][j], block_tok=toks[b][j],
                             gap=float(logits[toks[1][j]] - logits[toks[b][j]]),
                             top2=logits.topk(2).indices.tolist())
                rec["div"][b] = d
                if 10 in toks:
                    rec["vs_b10"][b] = toks[b] == toks[10]
            records.append(rec)
            print(f"[trace] {name} {len(records)}/{args.trace_samples} first diff vs greedy: "
                  + " ".join(f"b{b}={rec['div'][b]['at']}" for b in blocks[1:]), flush=True)
        summary = {b: summarize_trace(records, b, args.near) for b in blocks[1:]}
        report["trace"][name] = {"summary": summary, "records": records}
        for b, s in summary.items():
            print(f"[trace] {name} b{b}: {json.dumps(s)}", flush=True)
        save()

    # 3. backend
    def same_rate(ctx_blocks=(1, 10, 16)):
        hits = {b: 0 for b in ctx_blocks[1:]}
        n = 0
        for _, ids in prompts(args.backend_dataset, args.backend_samples):
            toks = {b: generate(ids, b) for b in ctx_blocks}
            n += 1
            for b in ctx_blocks[1:]:
                hits[b] += toks[b] == toks[1]
        return {b: h / n for b, h in hits.items()}

    report["backend"] = {}
    with sdpa_kernel(SDPBackend.MATH):
        report["backend"]["bf16_sdpa_math"] = same_rate()
    print(f"[backend] bf16 sdpa math, same as greedy: {report['backend']['bf16_sdpa_math']}", flush=True)
    save()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    target.float()
    draft.float()
    torch.cuda.empty_cache()
    report["backend"]["fp32"] = same_rate()
    print(f"[backend] fp32, same as greedy: {report['backend']['fp32']}", flush=True)
    save()
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
