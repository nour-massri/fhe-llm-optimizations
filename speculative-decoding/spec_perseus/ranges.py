"""Float64 Llama on a window's first tokens: every nonlinearity's input against its approximation's fitted range.

python ranges.py WINDOW.npz CONFIGS.json [n_tokens]   (PERSEUS_DECODER: the checkpoint)
"""
import json
import math
import os
import sys

import numpy as np

from perseus.examples.llama import hf
from perseus.examples.llama import weights as W


def main():
    win, cfg_path = sys.argv[1], sys.argv[2]
    z = np.load(win)
    T = int(sys.argv[3]) if len(sys.argv) > 3 else int(z["packed_start"][0]) // 8 * 8 + 1
    ids = [int(x) for x in z["ids"][:T]]
    cfg = json.load(open(cfg_path))
    hf.select(os.environ.get("PERSEUS_DECODER"))
    st = W.SafetensorsStore(hf.NAME)
    c = st.config
    H, Hk, D = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["hidden_size"])
    dh, eps = D // H, float(c["rms_norm_eps"])
    inv = np.asarray(cfg["model"]["rope_inv_freq"], dtype=np.float64)
    t = lambda n: st.tensor(n).astype(np.float64)
    x = t("model.embed_tokens.weight")[np.asarray(ids)]
    pos = np.arange(T)[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([pos, pos], 1)), np.sin(np.concatenate([pos, pos], 1))

    def rope(a):
        h = dh // 2
        return a * cos[:, None, :] + np.concatenate([-a[..., h:], a[..., :h]], -1) * sin[:, None, :]

    def ms_check(tag, b, a, n):
        cs = float(n.get("center_scale", 1.0)) ** 2
        zz = (a * a).mean(1) / cs
        lo, hi = float(n["cheb_lo"]), float(n["cheb_hi"])
        bad = np.where((zz < lo) | (zz > hi))[0]
        print(f"L{b:2d} {tag}: ms/c^2 [{zz[1:].min():.4g}, {zz[1:].max():.4g}] fit [{lo:.4g}, {hi:.4g}]"
              + (f"  OUT at pos {bad.tolist()[:8]} (z {zz[bad][:4].round(4).tolist()})" if len(bad[bad > 0]) else ""))

    for b in range(int(c["num_hidden_layers"])):
        p = f"model.layers.{b}."
        n1, n2 = cfg["norm"][f"layers.{b}.ln1"], cfg["norm"][f"layers.{b}.ln2"]
        sm, act = cfg["softmax"][f"layers.{b}.attn"], cfg["silu"][f"layers.{b}.mlp.act"]
        ms_check("ln1", b, x, n1)
        nx = x / np.sqrt((x * x).mean(1, keepdims=True) + eps) * t(p + "input_layernorm.weight")
        q = rope((nx @ t(p + "self_attn.q_proj.weight").T).reshape(T, H, dh))
        k = rope((nx @ t(p + "self_attn.k_proj.weight").T).reshape(T, Hk, dh))
        v = (nx @ t(p + "self_attn.v_proj.weight").T).reshape(T, Hk, dh)
        k, v = np.repeat(k, H // Hk, 1), np.repeat(v, H // Hk, 1)
        s = np.einsum("thd,shd->hts", q, k) / math.sqrt(dh)
        s = s + np.triu(np.full((T, T), -np.inf), 1)[None]
        centred = "ref_keys" in sm
        u = s - s[:, :, :1] if centred else s
        uu = np.where(np.isfinite(u), u, np.nan)[:, 1:, :]
        umax, umin = np.nanmax(uu, axis=(0, 2)), np.nanmin(uu, axis=(0, 2))
        lo, hi = float(sm["clip_lo"]), float(sm["clip_hi"])
        bad = np.where((umax > hi) | (umin < lo))[0] + 1
        print(f"L{b:2d} softmax{' (centred)' if centred else ''}: u [{np.nanmin(umin):.3g}, {np.nanmax(umax):.3g}] "
              f"fit [{lo:.3g}, {hi:.3g}]" + (f"  OUT at pos {bad.tolist()[:8]} (max {umax[bad - 1][:4].round(2).tolist()},"
                                              f" min {umin[bad - 1][:4].round(2).tolist()})" if len(bad) else ""))
        a = np.exp(s - s.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        o = np.einsum("hts,shd->thd", a, v).reshape(T, D)
        x = x + o @ t(p + "self_attn.o_proj.weight").T
        ms_check("ln2", b, x, n2)
        n = x / np.sqrt((x * x).mean(1, keepdims=True) + eps) * t(p + "post_attention_layernorm.weight")
        g = n @ t(p + "mlp.gate_proj.weight").T
        xm = float(act.get("xmax", np.inf))
        gm = np.abs(g[1:]).max(1)
        bad = np.where(gm > xm)[0] + 1
        print(f"L{b:2d} silu: |x| max {gm.max():.4g} fit {xm:.4g}" + (f"  OUT at pos {bad.tolist()[:8]} "
                                                                     f"({gm[bad - 1][:4].round(2).tolist()})" if len(bad) else ""))
        x = x + ((g / (1 + np.exp(-g))) * (n @ t(p + "mlp.up_proj.weight").T)) @ t(p + "mlp.down_proj.weight").T
        sys.stdout.flush()


if __name__ == "__main__":
    main()
