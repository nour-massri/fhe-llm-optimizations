"""Real DFlash drafter activations for the Perseus twin (GPU, dflash-accept venv).

One GSM8K prompt plus the target's greedy continuation gives a committed sequence; the
drafter runs one round at context length C (positions 0..C-1, C - 1 a multiple of 16 so
the encrypted context after the BOS fills whole complex ciphertexts) on the block
[seq[C], mask x (b - 1)] at positions C..C+b-1, in float32, as ``dflash_generate``'s
first round does with a cold draft cache::

    python speculative-decoding/dflash_fhe/capture_acts.py --ctx 129 --blocks 16,10 \
        --out /orcd/scratch/orcd/011/iwk/dflash-accept/results_fhe/acts_c129.npz

Saved: ``fused`` (C, 4096) context rows after fc + hidden_norm; per block b ``x_b<b>`` the
layer-0 input rows, ``h_b<b>`` (L, b, 4096) every layer's output on the draft rows,
``final_b<b>`` the final norm's output, ``draft_b<b>`` the drafter's argmax tokens for
positions C+1..C+b-1; ``target_next`` the target's greedy tokens there; ``seq`` the ids.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", default="unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--draft", default="z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat")
    ap.add_argument("--ctx", type=int, default=129)
    ap.add_argument("--blocks", default="16,10")
    ap.add_argument("--max-prompt", type=int, default=0, help="longest prompt taken (default ctx - 8)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dflash.benchmark import apply_chat_template, load_and_process_dataset
    from dflash.model import DFlashDraftModel, _draft_value, extract_context_feature

    C = a.ctx
    if (C - 1) % 16:
        raise SystemExit(f"--ctx {C}: C - 1 must be a multiple of 16 (whole complex ciphertexts after the BOS)")
    blocks = [int(b) for b in a.blocks.split(",")]
    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.target)
    target = AutoModelForCausalLM.from_pretrained(a.target, dtype=torch.bfloat16, attn_implementation="sdpa")
    target = target.to(dev).eval()
    draft = DFlashDraftModel.from_pretrained(a.draft, dtype=torch.float32, attn_implementation="sdpa").to(dev).eval()
    mask_id = int(draft.mask_token_id)
    emb_scale = float(_draft_value(draft.config, "input_embedding_scale", 1.0))

    data = load_and_process_dataset("gsm8k")
    order = list(range(len(data)))
    random.Random(42).shuffle(order)
    limit = a.max_prompt or C - 8
    for idx in order:
        text = apply_chat_template(tok, [{"role": "user", "content": data[idx]["turns"][0]}], None)
        ids = tok.encode(text, return_tensors="pt", add_special_tokens=False).to(dev)
        if ids.shape[1] <= limit:
            break
    P = int(ids.shape[1])
    need = C + max(blocks) + 1 - P
    with torch.inference_mode():
        gen = target.generate(ids, max_new_tokens=need + 8, do_sample=False, temperature=None, top_p=None)
    seq = gen[:, :C + max(blocks) + 1]
    if seq.shape[1] < C + max(blocks) + 1:
        raise SystemExit(f"greedy continuation stopped at {seq.shape[1]} tokens (< {C + max(blocks) + 1})")
    print(f"gsm8k idx {idx}: prompt {P} tokens, context C={C} ({C - P} generated), block start token "
          f"{tok.decode(seq[0, C])!r}", flush=True)

    out = {"seq": seq[0].cpu().numpy(), "ctx": np.int64(C), "prompt_len": np.int64(P), "gsm8k_idx": np.int64(idx),
           "mask_id": np.int64(mask_id)}
    t0 = time.time()
    with torch.inference_mode():
        o = target(seq[:, :C], output_hidden_states=True)
        raw = extract_context_feature(o.hidden_states, draft.target_layer_ids).float()       # (1, C, 5 * 4096)
        fused = draft.hidden_norm(draft.fc(raw))
        out["fused"] = fused[0].double().cpu().numpy()
        # the target's greedy next tokens after each block position (what a verify would accept)
        o2 = target(seq)
        out["target_next"] = o2.logits[0].argmax(-1).cpu().numpy()          # target_next[p] = argmax after seq[:p+1]
        head = target.lm_head
        for b in blocks:
            block = torch.full((1, b), mask_id, dtype=torch.long, device=dev)
            block[0, 0] = seq[0, C]
            x = torch.nn.functional.embedding(block, target.get_input_embeddings().weight).float() * emb_scale
            pos = torch.arange(C + b, device=dev)[None]
            outs = []
            hooks = [layer.register_forward_hook(lambda m, i, y, outs=outs: outs.append(y[0].detach()))
                     for layer in draft.layers]
            try:
                fin = draft(target_hidden=raw, noise_embedding=x, position_ids=pos)
            finally:
                for h in hooks:
                    h.remove()
            logits = head(fin[:, 1:].to(head.weight.dtype)).float()
            out[f"x_b{b}"] = x[0].double().cpu().numpy()
            out[f"h_b{b}"] = torch.stack(outs).double().cpu().numpy()
            out[f"final_b{b}"] = fin[0].double().cpu().numpy()
            out[f"draft_b{b}"] = logits[0].argmax(-1).cpu().numpy()
            tgt = out["target_next"][C:C + b - 1]
            agree = int(np.cumprod(out[f"draft_b{b}"] == tgt).sum())
            print(f"b={b}: draft {tok.decode(out[f'draft_b{b}'])!r}\n      target {tok.decode(tgt)!r}  "
                  f"accepted prefix {agree}/{b - 1}", flush=True)
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **out)
    meta = {k: (int(v) if np.ndim(v) == 0 else list(np.shape(v))) for k, v in out.items()}
    print(json.dumps(meta), f"\nwrote {path} ({time.time() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
