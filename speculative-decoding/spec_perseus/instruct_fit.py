"""Refit the approximation sites a chat checkpoint's activations overflow, on held-out chat windows (float64).

The shipped Llama configs are fitted on base Llama-3.1-8B over OpenWebText; the Instruct checkpoint's chat template
(e.g. <|start_header_id|> right after BOS) drives some sites past their fitted range. This runs the float64 model on
UltraChat conversations (chat template, T tokens), measures every site at positions >= 1, and refits only the sites
the data overflows: SiLU (THOR composite at xmax = --act-safety x the new max, same degrees; its single series is
then derived at runtime) and the RMSNorm inverse sqrt (its Chebyshev band widened, the centring scale and output
scale kept, so the folded weights and their caches stay valid). Softmax ranges are reported, not refitted. The
benchmark windows (--check) are measured for coverage only.

python instruct_fit.py --base CONFIGS.json --out OUT.json [--n 32 --T 128] [--check W1.npz W2.npz ...]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

from perseus.examples.llama import hf
from perseus.examples.llama import weights as W


def chat_windows(n, T, tok):
    from datasets import load_dataset
    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="test_sft")
    out = []
    for ex in ds:
        text = tok.apply_chat_template(ex["messages"], tokenize=False)
        ids = list(tok(text, add_special_tokens=False)["input_ids"])
        if len(ids) >= T:
            out.append(ids[:T])
        if len(out) >= n:
            break
    return np.asarray(out)


class Model:
    def __init__(self, cfg):
        hf.select(os.environ.get("PERSEUS_DECODER"))
        self.st = W.SafetensorsStore(hf.NAME)
        c = self.st.config
        self.H, self.Hk, self.D = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["hidden_size"])
        self.dh, self.eps, self.L = self.D // self.H, float(c["rms_norm_eps"]), int(c["num_hidden_layers"])
        self.inv = np.asarray(cfg["model"]["rope_inv_freq"], dtype=np.float64)

    def t(self, n):
        return self.st.tensor(n).astype(np.float64)

    def stats(self, seqs, cfg):
        """Per layer, per site: arrays over (sequence, position >= 1)."""
        out = [dict() for _ in range(self.L)]
        xs = [self.t("model.embed_tokens.weight")[np.asarray(s)] for s in seqs]
        dh = self.dh
        for b in range(self.L):
            p = f"model.layers.{b}."
            sm = cfg["softmax"][f"layers.{b}.attn"]
            W = {k: self.t(p + k + ".weight") for k in ("input_layernorm", "self_attn.q_proj", "self_attn.k_proj",
                                                        "self_attn.v_proj", "self_attn.o_proj",
                                                        "post_attention_layernorm", "mlp.gate_proj", "mlp.up_proj",
                                                        "mlp.down_proj")}
            acc = {k: [] for k in ("ms1", "abs1", "ms2", "abs2", "gate", "umax", "umin")}
            for j, x in enumerate(xs):
                T = x.shape[0]
                pos = np.arange(T)[:, None] * self.inv[None, :]
                cos, sin = np.cos(np.concatenate([pos, pos], 1)), np.sin(np.concatenate([pos, pos], 1))

                def rope(a):
                    h = dh // 2
                    return a * cos[:, None, :] + np.concatenate([-a[..., h:], a[..., :h]], -1) * sin[:, None, :]
                acc["ms1"].append((x[1:] ** 2).mean(1)); acc["abs1"].append(np.abs(x[1:]).max(1))
                n = x / np.sqrt((x * x).mean(1, keepdims=True) + self.eps) * W["input_layernorm"]
                q = rope((n @ W["self_attn.q_proj"].T).reshape(T, self.H, dh))
                k = np.repeat(rope((n @ W["self_attn.k_proj"].T).reshape(T, self.Hk, dh)), self.H // self.Hk, 1)
                v = np.repeat((n @ W["self_attn.v_proj"].T).reshape(T, self.Hk, dh), self.H // self.Hk, 1)
                s = np.einsum("thd,shd->hts", q, k) / math.sqrt(dh) + np.triu(np.full((T, T), -np.inf), 1)[None]
                u = s - s[:, :, :1] if "ref_keys" in sm else s
                uu = np.where(np.isfinite(u), u, np.nan)[:, 1:, :]
                acc["umax"].append(np.nanmax(uu, axis=(0, 2))); acc["umin"].append(np.nanmin(uu, axis=(0, 2)))
                a = np.exp(s - s.max(-1, keepdims=True))
                a /= a.sum(-1, keepdims=True)
                x = x + np.einsum("hts,shd->thd", a, v).reshape(T, self.D) @ W["self_attn.o_proj"].T
                acc["ms2"].append((x[1:] ** 2).mean(1)); acc["abs2"].append(np.abs(x[1:]).max(1))
                n = x / np.sqrt((x * x).mean(1, keepdims=True) + self.eps) * W["post_attention_layernorm"]
                g = n @ W["mlp.gate_proj"].T
                acc["gate"].append(np.abs(g[1:]).max(1))
                xs[j] = x + ((g / (1 + np.exp(-g))) * (n @ W["mlp.up_proj"].T)) @ W["mlp.down_proj"].T
            out[b] = {k: np.concatenate(v) for k, v in acc.items()}
            print(f"[fit] layer {b} measured", flush=True)
        return out


def norm_z(n, ms, eps):
    return float(n["center_scale"]) ** 2 * (ms + eps)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--act-safety", type=float, default=1.5)
    ap.add_argument("--norm-safety", type=float, default=2.0)
    ap.add_argument("--norm-err", type=float, default=1e-5)
    ap.add_argument("--check", nargs="*", default=[])
    a = ap.parse_args()
    cfg = json.load(open(a.base))
    m = Model(cfg)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(hf.NAME)
    t0 = time.time()
    seqs = chat_windows(a.n, a.T, tok)
    print(f"[fit] {len(seqs)} UltraChat test_sft windows of {a.T} tokens ({time.time() - t0:.0f}s)", flush=True)
    cal = m.stats(list(seqs), cfg)
    chk = m.stats([[int(x) for x in np.load(w)["ids"]] for w in a.check], cfg) if a.check else None

    sys.path.insert(0, os.path.join(os.environ.get("PERSEUS_ROOT", "."), "scripts", "utils"))
    from refit_norm_cheb import fit_site
    sys.path.insert(0, os.path.join(os.environ.get("PERSEUS_ROOT", "."), "python"))
    from perseus.examples.llama.calibrate import fit_silu
    new = json.loads(json.dumps(cfg))
    changed = []
    for b in range(m.L):
        st, ck = cal[b], (chk[b] if chk else None)
        act = new["silu"][f"layers.{b}.mlp.act"]
        g = float(st["gate"].max())
        gck = float(ck["gate"].max()) if ck else float("nan")
        flag = g * a.act_safety > float(act["xmax"]) or (ck and gck > float(act["xmax"]))
        line = f"L{b:2d} silu max|x| chat {g:.3g} bench {gck:.3g} xmax {float(act['xmax']):.3g}"
        if flag:
            gmax = max(g, gck if ck else 0.0, float(act.get("data_max", 0.0)))
            fit = fit_silu(gmax, a.act_safety, len(act["thor_p1"]) - 1, len(act["thor_p2"]) - 1)
            for k in ("single_cheb_coeffs",):
                act.pop(k, None)
            act.update(fit)
            line += f" -> refit xmax {fit['xmax']:.3g} (err {fit['fit_err_max']:.2g})"
            changed.append(f"layers.{b}.mlp.act")
        print("[fit] " + line, flush=True)
        for site, key in (("ln1", "ms1"), ("ln2", "ms2")):
            n = new["norm"][f"layers.{b}.{site}"]
            z = norm_z(n, st[key], m.eps)
            zc = norm_z(n, ck[key], m.eps) if ck else z
            lo, hi = float(n["cheb_lo"]), float(n["cheb_hi"])
            zlo, zhi = min(z.min(), zc.min()), max(z.max(), zc.max())
            line = f"L{b:2d} {site} z chat [{z.min():.3g}, {z.max():.3g}] bench [{zc.min():.3g}, {zc.max():.3g}] fit [{lo:.3g}, {hi:.3g}]"
            if zlo < lo or zhi > hi:
                lo2, hi2 = min(lo, z.min() / a.norm_safety, zc.min()), max(hi, z.max() * a.norm_safety, zc.max())
                (d, _), deg, nr, coef, err = fit_site(lo2, hi2, float(n["inv_out_scale"]), a.norm_err, 63)
                n.update(cheb_coeffs=[float(v) for v in coef], cheb_lo=lo2, cheb_hi=hi2, cheb_nr_iters=nr,
                         fit_err=err, depth=d, data_lo=float(zlo), data_hi=float(zhi))
                line += f" -> refit [{lo2:.3g}, {hi2:.3g}] deg {deg} nr {nr} depth {d} err {err:.2g}"
                changed.append(f"layers.{b}.{site}")
            print("[fit] " + line, flush=True)
        sm = new["softmax"][f"layers.{b}.attn"]
        ulo, uhi = float(st["umin"].min()), float(st["umax"].max())
        line = (f"L{b:2d} softmax{' (centred)' if 'ref_keys' in sm else ''} u chat [{ulo:.3g}, {uhi:.3g}]"
                + (f" bench [{float(ck['umin'].min()):.3g}, {float(ck['umax'].max()):.3g}]" if ck else "")
                + f" fit [{float(sm['clip_lo']):.3g}, {float(sm['clip_hi']):.3g}]")
        if ulo < float(sm["clip_lo"]) or uhi > float(sm["clip_hi"]) or (ck and (
                float(ck["umin"].min()) < float(sm["clip_lo"]) or float(ck["umax"].max()) > float(sm["clip_hi"]))):
            line += "  OUT (not refitted)"
        print("[fit] " + line, flush=True)
    new.setdefault("meta", {})["instruct_refit"] = {
        "base": a.base, "model": hf.NAME, "data": f"UltraChat test_sft, {len(seqs)} x {a.T} tokens (chat template)",
        "check": a.check, "changed": changed}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(new, f)
    print(f"[fit] {len(changed)} sites refitted: {changed}\n[fit] wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
