"""One DFlash drafter layer on Perseus's prefill packing (CKKS, N = 32768), plus its float64 references.

Fixes over perseus/examples/llama/dflash.py (never executed end to end):

- ln1 / ln2 gammas: Perseus's RMSNorm leaves gamma * descale to the next linear, so the draft rows (after ln1)
  and the context rows (no ln1) need two K/V encodings: ``kv_d`` folded, ``kv_c`` not.
- scales: ``norm_all`` returns 2 ios x / rms; Q and K leave the qkv linear at scale 1 (the per-head norm's
  Chebyshev band is calibrated there) and V at 1/2 (``kv = K + 0.5 i V``); q_norm / k_norm apply 0.5 gamma, so
  attention sees Q / K / V at 1/2 as ``prefill_attention`` expects.
- Llama's linears: Q real, K + iV one fused complex linear, gate / up / down output-packed, the gate carrying
  ln2's gamma over the SiLU's xmax (GELU_FOLD).
- BOS (context position 0) is a public prefix key / value computed in plaintext (k_norm exact, RoPE identity);
  the encrypted context is positions 1 .. C-1, ``Chunks(C - 1, t, base=1)``, a multiple of 2t so the draft
  ciphertexts follow on a ciphertext boundary (plain list concatenation, no re-packing).
- draft-only queries (``prefill_attention(q0=...)``, the patched perseus/impl/prefill.py): the softmax runs on
  the draft chunks only; ``draft_only=False`` keeps dflash.py's zero queries on every context chunk.
- layer 0's mask rows are public zeros (ms ~ 1e-45): ln1 / q_norm / k_norm treat their lanes as empty
  (``live``), as the plaintext mirror leaves them exact.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace

import numpy as np

H, H_KV, DH, HID, E_REAL, EPS = 32, 8, 128, 4096, 12288, 1e-6
NORM_PERIOD = 256          # norm_all's shared inverse-sqrt period (the Llama port's PF_NORM_SHARE)


def dims():
    from perseus.impl.layout import Dims
    return Dims(32768, HID, HID, H, H, 16384, E_REAL)


# ── weights and configs ────────────────────────────────────────────────────────────────────────

class Drafter:
    """The drafter checkpoint (keys without a `model.` prefix) as float64 numpy."""

    def __init__(self, snapshot):
        from safetensors import safe_open
        self.f = safe_open(os.path.join(snapshot, "model.safetensors"), framework="pt")
        self.config = json.load(open(os.path.join(snapshot, "config.json")))

    def t(self, name):
        return self.f.get_tensor(name).double().numpy()

    def layer(self, b):
        p = f"layers.{b}."
        n = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
             "qn": "self_attn.q_norm", "kn": "self_attn.k_norm", "ln1": "input_layernorm",
             "ln2": "post_attention_layernorm", "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}
        return {k: self.t(p + v + ".weight") for k, v in n.items()}


def load_cfgs(path):
    """configs_llama.json (the drafter calibration) -> per-layer SimpleNamespace(ln1, ln2, qn, kn, act, sm)."""
    from perseus.examples.llama.config import parse_rmsnorm
    from perseus.impl.config import parse_gelu, parse_softmax
    j = json.load(open(path))
    L = int(j["model"]["n_layers"])
    norm = {k: parse_rmsnorm(v) for k, v in j["norm"].items()}
    layers = [SimpleNamespace(ln1=norm[f"layers.{b}.ln1"], ln2=norm[f"layers.{b}.ln2"], qn=norm[f"layers.{b}.qn"],
                              kn=norm[f"layers.{b}.kn"], act=parse_gelu(j["silu"][f"layers.{b}.mlp.act"]),
                              sm=parse_softmax(j["softmax"][f"layers.{b}.attn"])) for b in range(L)]
    return SimpleNamespace(layers=layers, norm=norm, inv_freq=np.asarray(j["model"]["rope_inv_freq"], np.float64))


def expand_kv(W):
    """(in, H_KV DH) -> (in, H DH): query head h reads KV head h // (H / H_KV)."""
    g = H // H_KV
    cols = (np.arange(H)[:, None] // g * DH + np.arange(DH)[None, :]).ravel()
    return W[:, cols]


def encode_layer(m, cfg, d):
    """The layer's EncodedLinears (Llama's cachemir_complex packing; columns head-interleaved)."""
    from perseus.impl.layout import rearrange_qkv_weights as rq, rearrange_wo_weights as ro
    from perseus.impl.linear import EncodedLinear
    from perseus.examples.llama.weights import pad
    N = d.N
    g1 = m["ln1"] * cfg.ln1.descale
    g2 = m["ln2"] * cfg.ln2.descale
    Wq, Wk, Wv = m["q"].T, expand_kv(m["k"].T), expand_kv(m["v"].T)

    def kv(g):
        return rq(Wk * g[:, None], H) + 0.5j * rq(Wv * g[:, None], H)

    def enc(W, i, o, op=False):
        return EncodedLinear.encode(W, N, i, o, outputpack=op)
    return SimpleNamespace(
        q=enc(rq(Wq * g1[:, None], H), HID, HID),
        kv_d=enc(kv(g1), HID, HID),
        kv_c=enc(kv(np.ones(HID)), HID, HID),
        out=enc(ro(m["o"].T, H), HID, HID),
        gate=enc(pad(m["gate"].T * (g2 / cfg.act.xmax)[:, None], HID, d.E), HID, d.E, True),
        up=enc(pad(m["up"].T * g2[:, None], HID, d.E), HID, d.E, True),
        down=enc(pad(m["down"].T, d.E, HID), d.E, HID, True),
        qn=m["qn"], kn=m["kn"])


def bos_prefix(m, f0, d):
    """Context position 0's key / value (k_norm exact, RoPE at 0 the identity) as prefill_attention's prefix."""
    from perseus.examples.llama.prefix import expanded_heads
    k = (m["k"] @ f0).reshape(H_KV, DH)
    k = k / np.sqrt((k * k).mean(-1, keepdims=True) + EPS) * m["kn"]
    v = m["v"] @ f0
    kf = expanded_heads(k.ravel(), H, H_KV, DH, d.H)
    vf = expanded_heads(v, H, H_KV, DH, d.H)
    return np.repeat(kf, d.t), np.repeat(vf, d.t)


# ── the encrypted layer ───────────────────────────────────────────────────────────────────────

def _norm_heads(rt, Xs, ch, cfg, gamma, tag):
    """Per-head RMSNorm of complex ciphertexts at scale 1 (both real halves), gamma applied."""
    from perseus.impl.norm import _rms_norm_per_head_on
    from perseus.impl.poly import im_cleanse
    from perseus.impl.prefill import join
    ops = rt.ops
    out = []
    for c, X in enumerate(Xs):
        if not ch.has(2 * c):
            out.append(X)           # no live lane: public zeros stay as they are
            continue
        ops.bootstrap_hint(X, ops.headroom(2), True)
        na = _rms_norm_per_head_on(rt, im_cleanse(ops, X), cfg, ch.lanes(2 * c), gamma=gamma, tag=f"{tag}.{c}.a")
        if ch.has(2 * c + 1):
            nb = _rms_norm_per_head_on(rt, im_cleanse(ops, ops.mult_i(X)), cfg, ch.lanes(2 * c + 1),
                                       gamma=gamma, tag=f"{tag}.{c}.b")
            out.append(join(ops, na, ops.negate(nb)))
        else:
            out.append(na)
    return out


def context_kv(rt, ctx, w, cfg, ch_c, tap=None):
    """Context K (post k_norm) and V at 1/2 from the fused rows (scale 1): what a drafter K/V cache holds."""
    from perseus.impl.prefill import dense_linear
    d = rt.dims
    tap = tap or (lambda *a: None)
    with rt.step("ctx"):
        with rt.step("qkv"):
            Kc, Vc = dense_linear(rt, ctx, [w.kv_c], ch_c, d.t, d.t, 1.0, 1.0)
        tap("k_c", Kc, ch_c); tap("v_c", Vc, ch_c)
        with rt.step("k_norm"):
            Kc = _norm_heads(rt, Kc, ch_c, cfg.kn, 0.5 * w.kn, "kn.c")
        tap("kn_c", Kc, ch_c)
    return Kc, Vc


def dflash_layer(rt, X, w, cfg, ch_d, ch_c, rope, prefix, ctx=None, ctx_kv=None, live=None, draft_only=True,
                 tap=None):
    """One drafter layer. X: the draft residual (ch_d.n_ct complex ciphertexts, scale 1). The context: its fused
    rows `ctx` (scale 1; K/V recomputed here) or a cached `ctx_kv` = (Kc, Vc) at 1/2. `prefix`: bos_prefix.
    `live`: Chunks of the draft rows that are not public zeros (layer 0: the committed token). Returns the new
    draft residual (scale 1)."""
    from perseus.examples.llama.prefill import glu_pair
    from perseus.impl.prefill import Chunks, dense_linear, encode_prompt, norm_all, prefill_attention
    ops, d = rt.ops, rt.dims
    tap = tap or (lambda *a: None)
    live = live or ch_d
    if ch_c.T % (2 * d.t):
        raise ValueError(f"encrypted context length {ch_c.T} must be a multiple of 2t = {2 * d.t}")
    if ctx_kv is None:
        ctx_kv = context_kv(rt, ctx, w, cfg, ch_c, tap)
    Kc, Vc = ctx_kv
    skip = X
    with rt.step("ln_1"):
        Y = norm_all(rt, X, cfg.ln1, live, rms=True, max_period=NORM_PERIOD)
    tap("ln1", Y, ch_d)
    with rt.step("qkv"):
        Kd, Vd, Q = dense_linear(rt, Y, [w.kv_d, w.q], ch_d, d.t, d.t, 0.5, 1.0)
    tap("q", Q, ch_d); tap("k_d", Kd, ch_d); tap("v_d", Vd, ch_d)
    with rt.step("q_norm"):
        Q = _norm_heads(rt, Q, live, cfg.qn, 0.5 * w.qn, "qn")
    with rt.step("k_norm"):
        Kd = _norm_heads(rt, Kd, live, cfg.kn, 0.5 * w.kn, "kn.d")
    tap("qn", Q, ch_d); tap("kn_d", Kd, ch_d)
    ch = Chunks(ch_c.T + ch_d.T, d.t, base=ch_c.base, bidir=True)
    if draft_only:
        Qin, q0 = Q, ch_c.n_chunks
    else:
        Qin, q0 = encode_prompt(rt, np.zeros((ch_c.T, d.hid)), ch_c) + Q, 0
    with rt.step("attn"):
        O = prefill_attention(rt, Qin, Kc + Kd, Vc + Vd, cfg.sm, ch, rope=rope, prefix=prefix, q0=q0)
    O = O[len(O) - ch_d.n_ct:]
    tap("attn", O, ch_d)
    with rt.step("out_proj"):
        (A,) = dense_linear(rt, O, [w.out], ch_d, d.t, d.t, 1.0, 1.0)
    X = [ops.add(a, s) for a, s in zip(A, skip)]
    tap("res1", X, ch_d)
    skip = X
    with rt.step("ln_2"):
        Y = norm_all(rt, X, cfg.ln2, ch_d, rms=True, max_period=NORM_PERIOD)
    tap("ln2", Y, ch_d)
    with rt.step("gate_up"):
        G, U = dense_linear(rt, Y, [w.gate, w.up], ch_d, d.t, d.tp_E, 0.5, 0.5)
    tap("gate", G, ch_d); tap("up", U, ch_d)
    with rt.step("glu"):
        Hh = [glu_pair(rt, g, u, cfg.act) for g, u in zip(G, U)]
    tap("glu", Hh, ch_d)
    with rt.step("down"):
        (Dn,) = dense_linear(rt, Hh, [w.down], ch_d, d.tp_E, d.t, 0.5, 1.0)
    X = [ops.add(a, s) for a, s in zip(Dn, skip)]
    tap("out", X, ch_d)
    return X


# ── decoding taps ─────────────────────────────────────────────────────────────────────────────

def decode_hid(rt, cts, ch, n_feat=HID):
    """(T, n_feat) rows of hid-layout complex ciphertexts (stride t)."""
    from perseus.impl.prefill import decrypt_prompt
    return decrypt_prompt(rt, cts, ch, n_feat)


def decode_E(rt, cts, ch, n_feat=E_REAL):
    """(T, n_feat) rows of the MLP layout (dense_linear hid -> E: pair p on lane p % tp_E of ciphertext
    p // tp_E, feature interleave_idx(m) at slot m tp_E + lane)."""
    from perseus.impl.layout import interleave_idx
    d = rt.dims
    tp = d.tp_E
    m = np.arange(d.N // tp)
    feat = interleave_idx(m, d.hid, d.E)
    ok = feat < n_feat
    rows = np.zeros((ch.T, n_feat))
    vs = [rt.ops.decrypt_slots_complex(X) for X in cts]
    for p in range(ch.n_pairs):
        c, lane = divmod(p, ch.t)
        v = vs[p // tp][m[ok] * tp + p % tp]
        rows[ch.idx(2 * c)[lane], feat[ok]] = v.real
        if ch.has(2 * c + 1) and lane < len(ch.idx(2 * c + 1)):
            rows[ch.idx(2 * c + 1)[lane], feat[ok]] = v.imag
    return rows


def inter(rows):
    """Head-interleave rows (T, H DH): column j H + h <- h DH + j (the Q/K/V/attention layout)."""
    r = np.arange(HID)
    return rows[:, (r % H) * DH + r // H]


# ── float64 references (exact, or the mirror of the approximations) ───────────────────────────

def _rms(x, g, cfg=None, exact_rows=None):
    """RMSNorm over the last axis, gamma g; cfg: the mirror (perseus rms_norm_ref) except `exact_rows`."""
    ex = x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * g
    if cfg is None:
        return ex
    import torch
    from perseus.examples.llama.ref import rms_norm_ref
    y = rms_norm_ref(torch.from_numpy(x), cfg, torch.from_numpy(np.broadcast_to(g, x.shape[-1:]).copy())).numpy()
    keep = np.zeros(x.shape[:-1], bool)
    if exact_rows is not None:
        keep[exact_rows] = True
    keep |= (x * x).mean(-1) <= 1e-12               # public zero rows (layer 0's mask rows)
    return np.where(keep[..., None], ex, y)


def _rope(a, pos, inv):
    """a (T, heads, DH), HF rotate-half."""
    ang = np.asarray(pos, np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([ang, ang], 1)), np.sin(np.concatenate([ang, ang], 1))
    rot = np.concatenate([-a[..., DH // 2:], a[..., :DH // 2]], -1)
    return a * cos[:, None] + rot * sin[:, None]


def layer_ref(x, fused, m, cfg, inv, mirror):
    """One drafter layer in float64 on draft rows x (b, HID) and context rows fused (C, HID) (row 0 = BOS):
    every tap in true units (the twin's taps are compared after dividing out their scales). `mirror`: the
    approximations (RMSNorm seed + Newton, THOR SiLU, THOR softmax) on the rows the port approximates."""
    if mirror:
        import torch
        from perseus.examples.llama.ref import silu_ref, softmax_ref
    b, C = x.shape[0], fused.shape[0]
    c = cfg if mirror else SimpleNamespace(ln1=None, ln2=None, qn=None, kn=None)
    r = {}
    r["ln1"] = _rms(x, 1.0, c.ln1)                                   # x / rms (gamma folded downstream)
    y = r["ln1"] * m["ln1"]
    q = y @ m["q"].T
    kd, vd = y @ m["k"].T, y @ m["v"].T
    kc, vc = fused @ m["k"].T, fused @ m["v"].T
    r["q"], r["k_d"], r["v_d"] = q, kd, vd
    r["k_c"], r["v_c"] = kc[1:], vc[1:]
    qn = _rms(q.reshape(b, H, DH), m["qn"], c.qn).reshape(b, HID)
    k = np.concatenate([kc, kd]).reshape(C + b, H_KV, DH)
    kn = _rms(k, m["kn"], c.kn, exact_rows=[0]).reshape(C + b, H_KV * DH)
    r["qn"], r["kn_d"], r["kn_c"] = qn, kn[C:], kn[1:C]
    v = np.concatenate([vc, vd]).reshape(C + b, H_KV, DH)
    pos = np.arange(C + b)
    qr = _rope(qn.reshape(b, H, DH), pos[C:], inv)
    kr = _rope(kn.reshape(C + b, H_KV, DH), pos, inv)
    s = np.einsum("bhd,khd->hbk", qr, np.repeat(kr, H // H_KV, axis=1)) / np.sqrt(DH)
    if mirror:
        st = torch.from_numpy(s)
        p = softmax_ref(st, torch.ones(s.shape[-2:], dtype=torch.bool), cfg.sm).numpy()
    else:
        p = np.exp(s - s.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
    o = np.einsum("hbk,khd->bhd", p, np.repeat(v, H // H_KV, axis=1)).reshape(b, HID)
    r["attn"] = o
    x1 = x + o @ m["o"].T
    r["res1"] = x1
    r["ln2"] = _rms(x1, 1.0, c.ln2)
    n = r["ln2"] * m["ln2"]
    g, u = n @ m["gate"].T, n @ m["up"].T
    r["gate"], r["up"] = g, u
    a = silu_ref(torch.from_numpy(g), cfg.act).numpy() if mirror else g / (1.0 + np.exp(-g))
    r["glu"] = a * u
    r["out"] = x1 + r["glu"] @ m["down"].T
    return r


def expand_rows(a):
    """(T, H_KV DH) -> (T, H DH) (GQA repeat), for the K/V taps."""
    return a.reshape(a.shape[0], H_KV, DH).repeat(H // H_KV, axis=1).reshape(a.shape[0], HID)


def tap_scales(cfg):
    """(layout, scale, true-tap transform) of each twin tap: twin = scale * transform(true)."""
    ios1, ios2 = cfg.ln1.inv_out_scale, cfg.ln2.inv_out_scale
    x = cfg.act.xmax
    hid = lambda a: inter(a)
    kv = lambda a: inter(expand_rows(a))
    return {"ln1": ("hid", 2 * ios1, lambda a: a), "q": ("hid", 1.0, hid), "k_d": ("hid", 1.0, kv),
            "v_d": ("hid", 0.5, kv), "k_c": ("hid", 1.0, kv), "v_c": ("hid", 0.5, kv), "kn_c": ("hid", 0.5, kv),
            "qn": ("hid", 0.5, hid), "kn_d": ("hid", 0.5, kv), "attn": ("hid", 1.0, hid),
            "res1": ("hid", 1.0, lambda a: a), "ln2": ("hid", 2 * ios2, lambda a: a),
            "gate": ("E", 0.5 / x, lambda a: a), "up": ("E", 0.5, lambda a: a), "glu": ("E", 2.0, lambda a: a),
            "out": ("hid", 1.0, lambda a: a)}


def rel(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))
