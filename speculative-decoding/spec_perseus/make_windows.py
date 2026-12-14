"""Prompt windows and plaintext DFlash round traces for the Perseus speculative-decoding runs (GPU, dflash-accept venv).

For each prompt: the chat-template ids (BOS first), the fp32 target's greedy continuation (the reference every
encrypted run is checked against), and greedy DFlash traces under

- ``fixed:<b>``: dflash_generate's policy, a block of b tokens (the committed token + b - 1 drafts) per round;
- ``packed``: the Perseus verify policy. K / V are cached in whole t = 8 token chunks of positions 1..C (position 0
  is the public BOS prefix), so a round's block is the committed tail past C (r = start - C tokens, 1..8, the last
  one the bonus) followed by 16 - r drafts: one complex ciphertext of 2t = 16 tokens. The drafter runs at block
  17 - r (its committed token + 16 - r masks).

    python speculative-decoding/spec_perseus/make_windows.py --per-dataset 2 --new-tokens 96 --out $S/spec-runs/windows

Writes ``<out>/<dataset>_<idx>.npz`` (``ids``: prompt + continuation, ``prompt_len``, per policy the rounds'
``start`` / ``r`` / ``drafts`` / ``accepted`` / ``produced`` / ``C``) and ``<out>/summary.json`` (tokens per round per
policy and prompt, and the verify contexts C each prompt needs).
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

T_LANES = 8
CT_TOKENS = 2 * T_LANES


def packed_block(start: int) -> tuple[int, int, int]:
    """(C, r, drafter block) of a round whose committed token is at `start` (positions 1..start - 1 have K / V)."""
    C = T_LANES * ((start - 1) // T_LANES)
    r = start - C
    return C, r, CT_TOKENS - r + 1


def traced_dflash(draft, target, input_ids, max_new_tokens, stop_ids, policy):
    """dflash_generate (greedy) with a per-round block size `policy(start) -> b`; returns (ids, rounds)."""
    import torch
    from dflash.model import _crop_to, _draft_value, _make_cache, _output_head, _raw_input_embeddings
    from dflash.model import extract_context_feature
    dev = target.device
    n_in = input_ids.shape[1]
    max_len = n_in + max_new_tokens
    out = torch.full((1, max_len + CT_TOKENS + 1), draft.mask_token_id, dtype=torch.long, device=dev)
    pos = torch.arange(out.shape[1], device=dev)[None]
    kv_t, kv_d = _make_cache(target.config), _make_cache(draft.config)
    o = target(input_ids, position_ids=pos[:, :n_in], past_key_values=kv_t, use_cache=True, logits_to_keep=1,
               output_hidden_states=True)
    out[:, :n_in] = input_ids
    out[:, n_in] = o.logits[:, -1].argmax(-1)
    hidden = extract_context_feature(o.hidden_states, draft.target_layer_ids)
    _crop_to(kv_t, n_in)
    stops = torch.tensor(stop_ids or [], dtype=torch.long, device=dev)
    scale = float(_draft_value(draft.config, "input_embedding_scale", 1.0))
    head = _output_head(target)
    rounds = []
    start = n_in
    stopped = bool(torch.isin(out[:, start], stops).any())
    while start + 1 < max_len and not stopped:
        b = policy(start)
        blk = out[:, start:start + b].clone()
        noise = _raw_input_embeddings(target, blk, scale)
        dh = draft(target_hidden=hidden, noise_embedding=noise, position_ids=pos[:, start - hidden.shape[1]:start + b],
                   past_key_values=kv_d, use_cache=True)[:, 1 - b:, :]
        _crop_to(kv_d, start)
        blk[:, 1:] = draft.compute_logits(dh, head).argmax(-1)
        o = target(blk, position_ids=pos[:, start:start + b], past_key_values=kv_t, use_cache=True,
                   output_hidden_states=True)
        post = o.logits.argmax(-1)
        acc = int((blk[:, 1:] == post[:, :-1]).cumprod(dim=1).sum(dim=1)[0])
        bonus = post[:, acc][0]
        out[:, start:start + acc + 1] = blk[:, :acc + 1]
        out[:, start + acc + 1] = bonus
        produced = min(acc + 1, max_len - start - 1)
        hit = torch.isin(out[0, start + 1:start + produced + 1], stops).nonzero(as_tuple=True)[0]
        if hit.numel():
            produced, stopped = int(hit[0]) + 1, True
        rounds.append({"start": start, "b": b, "drafts": blk[0, 1:].tolist(), "accepted": acc, "produced": produced})
        start += produced
        _crop_to(kv_t, start)
        hidden = extract_context_feature(o.hidden_states, draft.target_layer_ids)[:, :produced, :]
    return out[0, :min(start + 1, max_len)].tolist(), rounds


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--target", default="unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--draft", default="z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat")
    ap.add_argument("--datasets", default="gsm8k,mt-bench,humaneval,mbpp")
    ap.add_argument("--per-dataset", type=int, default=2)
    ap.add_argument("--max-prompt", type=int, default=160, help="skip prompts longer than this (tokens, BOS included)")
    ap.add_argument("--new-tokens", type=int, default=96)
    ap.add_argument("--fixed", default="8,10,12,16")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from dflash.benchmark import apply_chat_template, load_and_process_dataset, stop_token_ids
    from dflash.model import DFlashDraftModel

    dev = torch.device("cuda:0")
    torch.manual_seed(0)
    dt = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.target)
    target = AutoModelForCausalLM.from_pretrained(a.target, dtype=dt, attn_implementation="sdpa").to(dev).eval()
    draft = DFlashDraftModel.from_pretrained(a.draft, dtype=dt, attn_implementation="sdpa").to(dev).eval()
    stops = stop_token_ids(target, tok)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed = [int(b) for b in a.fixed.split(",") if b]
    policies = {f"fixed:{b}": (lambda s, b=b: b) for b in fixed}
    policies["packed"] = lambda s: packed_block(s)[2]
    summary = {"target": a.target, "draft": a.draft, "dtype": a.dtype, "new_tokens": a.new_tokens, "prompts": []}
    for name in a.datasets.split(","):
        data = load_and_process_dataset(name)
        order = list(range(len(data)))
        random.Random(42).shuffle(order)
        taken = 0
        for idx in order:
            if taken >= a.per_dataset:
                break
            text = apply_chat_template(tok, [{"role": "user", "content": data[idx]["turns"][0]}], None)
            ids = tok.encode(text, return_tensors="pt", add_special_tokens=False).to(dev)
            P = int(ids.shape[1])
            if P > a.max_prompt or int(ids[0, 0]) != tok.bos_token_id:
                continue
            taken += 1
            t0 = time.time()
            with torch.inference_mode():
                gen = target.generate(ids, max_new_tokens=a.new_tokens, do_sample=False, temperature=None,
                                      top_p=None, eos_token_id=stops)
                ref = gen[0].tolist()
                rec = {"ids": np.asarray(ref, np.int64), "prompt_len": np.int64(P)}
                row = {"name": f"{name}_{idx}", "dataset": name, "idx": idx, "prompt_len": P,
                       "generated": len(ref) - P, "policies": {}}
                for pol, fn in policies.items():
                    got, rounds = traced_dflash(draft, target, ids, a.new_tokens, stops, fn)
                    n = min(len(got), len(ref))
                    agree = next((i for i in range(P, n) if got[i] != ref[i]), n)
                    key = pol.replace(":", "")
                    rec[f"{key}_start"] = np.asarray([r["start"] for r in rounds], np.int64)
                    rec[f"{key}_b"] = np.asarray([r["b"] for r in rounds], np.int64)
                    rec[f"{key}_accepted"] = np.asarray([r["accepted"] for r in rounds], np.int64)
                    rec[f"{key}_produced"] = np.asarray([r["produced"] for r in rounds], np.int64)
                    width = max(r["b"] for r in rounds) - 1
                    rec[f"{key}_drafts"] = np.asarray([r["drafts"] + [-1] * (width - len(r["drafts"]))
                                                      for r in rounds], np.int64)
                    prod = [r["produced"] for r in rounds]
                    info = {"rounds": len(rounds), "tokens": sum(prod), "tokens_per_round": sum(prod) / len(prod),
                            "matches_greedy_until": agree - P, "same_as_greedy": got[:n] == ref[:n]}
                    if pol == "packed":
                        Cs = [packed_block(r["start"])[0] for r in rounds]
                        rec["packed_C"] = np.asarray(Cs, np.int64)
                        info["contexts"] = sorted(set(Cs))
                        info["prefill_tokens"] = P - 1
                    row["policies"][pol] = info
            np.savez_compressed(out_dir / f"{row['name']}.npz", **rec)
            np.save(out_dir / f"{row['name']}_window.npy", np.asarray(ref, np.int64)[None])
            summary["prompts"].append(row)
            print(f"{row['name']}: P={P} gen={row['generated']} "
                  + " ".join(f"{k}={v['tokens_per_round']:.2f}{'' if v['same_as_greedy'] else '!'}"
                             for k, v in row["policies"].items())
                  + f" C={row['policies']['packed']['contexts']} ({time.time() - t0:.0f}s)", flush=True)
    pols = list(policies)
    summary["mean_tokens_per_round"] = {
        p: float(np.mean([r["policies"][p]["tokens_per_round"] for r in summary["prompts"]])) for p in pols}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["mean_tokens_per_round"], indent=1))


if __name__ == "__main__":
    main()
