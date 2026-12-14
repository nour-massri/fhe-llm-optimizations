"""One DFlash drafter layer on a lane-packed draft block.

Float64 reference that matches the plaintext DFlash structure:

* residual stream = draft block only (``noise_embedding``)
* ``target_hidden`` fused once (``fc`` + ``hidden_norm``) and reused as K/V context
* each layer: LN → Q from draft; K/V = concat(ctx, draft) → per-head q/k norms →
  RoPE → bidirectional attention over ctx+draft → O → residual → LN → SwiGLU → residual

The FHE packing decision lives in ``geometry.pack_rows``: the draft residual of
length ``block_size`` becomes ``n_ciphertexts`` Cachemir ciphertexts. Context K/V
are a separate prefix (updated when a token commits), not re-packed every layer.
"""
from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np

from .geometry import DraftGeom, pack_cost


def rms_norm_rows(x: np.ndarray, eps: float, weight: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    ms = (x * x).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * w


def rms_norm_heads(x: np.ndarray, eps: float, weight: np.ndarray) -> np.ndarray:
    """``x`` is ``(T, H, d_head)``; ``weight`` length ``d_head`` shared across heads."""
    x = np.asarray(x, dtype=np.float64)
    w = np.asarray(weight, dtype=np.float64)
    ms = (x * x).mean(axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * w


def silu(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / (1.0 + np.exp(-x))


def rotate_half(x: np.ndarray) -> np.ndarray:
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """HF-style RoPE on ``(T, H, d_head)`` with ``cos/sin`` shaped ``(T, d_head)``."""
    return x * cos[:, None, :] + rotate_half(x) * sin[:, None, :]


@dataclasses.dataclass
class DraftLayerWeights:
    """One ``Qwen3DFlashDecoderLayer`` as plain matrices."""

    Wq: np.ndarray          # (H * d_head, dim)
    Wk: np.ndarray          # (H_kv * d_head, dim)
    Wv: np.ndarray
    Wo: np.ndarray          # (dim, H * d_head)
    Wgate: np.ndarray
    Wup: np.ndarray
    Wdown: np.ndarray
    ln1: np.ndarray
    ln2: np.ndarray
    q_norm: np.ndarray      # (d_head,)
    k_norm: np.ndarray
    eps: float = 1e-6


@dataclasses.dataclass
class DraftWeights:
    fc: np.ndarray                 # (n_ctx_layers * dim, dim)
    hidden_norm: np.ndarray
    layers: Sequence[DraftLayerWeights]
    final_norm: np.ndarray
    eps: float = 1e-6


def fuse_context(target_hidden: np.ndarray, w: DraftWeights) -> np.ndarray:
    """``hidden_norm(fc(concat target layers))`` — once per draft round."""
    x = np.asarray(target_hidden, dtype=np.float64)
    if x.ndim == 3:
        x = x.reshape(x.shape[0], -1)
    elif x.ndim != 2:
        raise ValueError("target_hidden must be (T_ctx, n_layers, dim) or (T_ctx, n_layers*dim)")
    return rms_norm_rows(x @ w.fc, w.eps, w.hidden_norm)


def draft_attention(
    draft: np.ndarray,
    ctx: np.ndarray,
    layer: DraftLayerWeights,
    g: DraftGeom,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """Non-causal attention: queries = draft, keys/values = concat(ctx, draft)."""
    draft = np.asarray(draft, dtype=np.float64)
    ctx = np.asarray(ctx, dtype=np.float64)
    Tq, dim = draft.shape
    if dim != g.dim:
        raise ValueError(f"draft dim {dim} != {g.dim}")

    dh = g.d_head_real
    H = g.H_real
    H_kv = layer.Wk.shape[0] // dh
    if H % H_kv:
        raise ValueError(f"H={H} not divisible by H_kv={H_kv}")

    q = rms_norm_heads((draft @ layer.Wq.T).reshape(Tq, H, dh), layer.eps, layer.q_norm)
    kv_in = np.concatenate([ctx, draft], axis=0)
    Tk = kv_in.shape[0]
    k = rms_norm_heads((kv_in @ layer.Wk.T).reshape(Tk, H_kv, dh), layer.eps, layer.k_norm)
    v = (kv_in @ layer.Wv.T).reshape(Tk, H_kv, dh)

    group = H // H_kv
    k = np.repeat(k, group, axis=1)
    v = np.repeat(v, group, axis=1)

    # DFlash: queries use the trailing draft positions of the joint cos/sin.
    q = apply_rope(q, cos[-Tq:], sin[-Tq:])
    k = apply_rope(k, cos, sin)

    scale = dh ** -0.5
    out = np.zeros((Tq, H, dh))
    for h in range(H):
        scores = q[:, h] @ k[:, h].T * scale
        p = np.exp(scores - scores.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        out[:, h] = p @ v[:, h]
    return out.reshape(Tq, H * dh) @ layer.Wo.T


def draft_layer(
    draft: np.ndarray,
    ctx: np.ndarray,
    layer: DraftLayerWeights,
    g: DraftGeom,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    x = rms_norm_rows(draft, layer.eps, layer.ln1)
    a = draft_attention(x, ctx, layer, g, cos, sin)
    h = draft + a
    y = rms_norm_rows(h, layer.eps, layer.ln2)
    return h + (silu(y @ layer.Wgate.T) * (y @ layer.Wup.T)) @ layer.Wdown.T


def draft_forward(
    noise: np.ndarray,
    target_hidden: np.ndarray,
    w: DraftWeights,
    g: DraftGeom,
    cos: np.ndarray,
    sin: np.ndarray,
) -> np.ndarray:
    """Full drafter body; returns final-norm hidden for the LM head."""
    ctx = fuse_context(target_hidden, w)
    h = np.asarray(noise, dtype=np.float64)
    for layer in w.layers:
        h = draft_layer(h, ctx, layer, g, cos, sin)
    return rms_norm_rows(h, w.eps, w.final_norm)


def packing_plan(g: DraftGeom) -> dict:
    """What the encrypted path should allocate for one draft forward."""
    cost = pack_cost(g)
    return {
        **cost,
        "layout": "prefill Chunks(bidir=True) over the draft block",
        "context_kv": "prefix / cache ciphertexts, not re-encoded each layer",
        "q_norm_k_norm": "rms_norm_per_head with stride tH",
        "avoid": "block_size independent decode streams",
    }
