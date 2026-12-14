"""Per-head RMSNorm on Cachemir-packed ciphertexts.

Qwen3 / DFlash apply ``q_norm`` and ``k_norm`` over ``d_head`` after the Q / K
projections. In the head-interleaved layout that is a reduction with stride
``tH = t * H``, not the full-hidden reduction ``rms_norm`` uses.

This module ships a pure-numpy reference that mirrors the Perseus slot layout,
plus an optional ``rms_norm_per_head`` that calls into ``perseus.impl`` when the
runtime is available.
"""
from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .geometry import DraftGeom, gamma_interleaved, head_cols


def _rotate_and_sum(x: np.ndarray, start: int, stop: int) -> np.ndarray:
    """``x += roll(x, -gap)`` for ``gap = start, 2 start, ... < stop`` (Perseus rotsum)."""
    y = np.array(x, copy=True)
    gap = start
    while gap < stop:
        y = y + np.roll(y, -gap)
        gap *= 2
    return y


def rms_norm_per_head_numpy(
    rows: np.ndarray,
    g: DraftGeom,
    *,
    eps: float = 1e-6,
    gamma: np.ndarray | None = None,
    inv_out_scale: float = 1.0,
) -> np.ndarray:
    """``inv_out_scale * gamma * x / sqrt(mean_{head}(x^2) + eps)`` on ``(T, hid)`` rows.

    ``gamma`` is either length ``d_head`` (shared across heads) or length ``hid``
    (already interleaved). Empty / padded heads past ``H_real`` stay zero.
    """
    x = np.asarray(rows, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != g.hid:
        raise ValueError(f"expected (T, {g.hid}), got {x.shape}")
    if gamma is None:
        gvec = np.ones(g.hid)
    else:
        gamma = np.asarray(gamma, dtype=np.float64).ravel()
        gvec = gamma_interleaved(gamma, g) if gamma.shape[0] == g.d_head_real else gamma
        if gvec.shape[0] != g.hid:
            raise ValueError(f"gamma hid {gvec.shape[0]} != {g.hid}")

    out = np.zeros_like(x)
    for h in range(g.H_real):
        cols = head_cols(g, h)
        block = x[:, cols]
        ms = (block * block).mean(axis=-1, keepdims=True)
        y = block / np.sqrt(ms + eps) * gvec[cols]
        out[:, cols] = inv_out_scale * y
    return out


def rms_norm_per_head_slots(
    slots: np.ndarray,
    g: DraftGeom,
    lanes: Sequence[int],
    *,
    eps: float = 1e-6,
    gamma: np.ndarray | None = None,
    center_scale: float = 1.0,
    inv_out_scale: float = 1.0,
) -> np.ndarray:
    """Same norm on one Cachemir slot vector (one real chunk's lanes).

    Uses the ``tH`` rotate-and-sum ladder so every head's sum of squares is
    broadcast onto that head's slots without a Python loop over heads.
    """
    v = np.asarray(slots, dtype=np.float64).ravel()
    if v.shape[0] != g.N:
        raise ValueError(f"expected {g.N} slots, got {v.shape[0]}")
    lanes = list(lanes)
    if any(l < 0 or l >= g.t for l in lanes):
        raise ValueError(f"lanes must be in [0, {g.t})")

    # Active real-head tokens only (match Perseus active masks).
    mask = np.zeros(g.N)
    for lane in lanes:
        for h in range(g.H_real):
            for j in range(g.d_head_real):
                mask[g.slot(j, h, lane)] = 1.0

    xs = center_scale * v * mask
    S = _rotate_and_sum(xs * xs, g.tH, g.N)  # sum over head-dim at each (head, lane)
    # Mean over d_head: divide by d_head_real (padded head dims are masked zero).
    inv = inv_out_scale / np.sqrt(S / g.d_head_real + eps * center_scale * center_scale)
    # Where S is exactly 0 (idle lanes / padded heads), keep 0.
    inv = np.where(mask > 0, inv, 0.0)

    if gamma is None:
        gvec = np.ones(g.hid)
    else:
        gamma = np.asarray(gamma, dtype=np.float64).ravel()
        gvec = gamma_interleaved(gamma, g) if gamma.shape[0] == g.d_head_real else gamma
    g_slots = np.zeros(g.N)
    for i, w in enumerate(gvec[: g.dim]):
        g_slots[i * g.t : i * g.t + g.t] = w

    return xs * inv * g_slots


def rms_norm_per_head(rt, x, cfg, g: DraftGeom, lanes, gamma=None, tag: str | None = None):
    """Perseus runtime wrapper: Chebyshev + Newton inverse-sqrt on the ``tH`` ladder.

    Requires ``perseus._pc`` (or the CPU fake session). Prefer
    ``rms_norm_per_head_numpy`` / ``rms_norm_per_head_slots`` for offline checks.
    """
    from perseus.impl.layout import lanes_mask, lanes_periodic
    from perseus.impl.poly import eval_chebyshev, im_cleanse, inv_sqrt_newton_d2, rotsum

    ops, d = rt.ops, rt.dims
    if (d.N, d.hid, d.H, d.t) != (g.N, g.hid, g.H, g.t):
        raise ValueError("DraftGeom does not match rt.dims")
    if not cfg.cheb_coeffs:
        raise ValueError("rms_norm_per_head: config needs cheb_coeffs")

    cs = tuple(round(math.sqrt(cfg.c_eff_sq(0)), 12) for _ in lanes)
    # Use a single center scale for the block (draft positions share a band).
    c = float(np.mean(cs)) if cs else 1.0
    dr = float(g.d_head_real)
    x2 = im_cleanse(ops, x)
    xs = rt.mult_mask(
        x2,
        ("dflash.qn.center", c, tuple(lanes)),
        lambda: lanes_mask(g.N, g.dim, g.t, [0.5 * c] * len(lanes)),
    )
    S = ops.tag_reduce(rotsum(ops, ops.square(xs), g.tH, g.N), g.tH)
    seed_mid = 0.5 * (cfg.cheb_lo + cfg.cheb_hi) * dr
    S = rt.add_mask(
        S,
        ("dflash.qn.eps", cfg.epsilon, c, tuple(lanes)),
        lambda: lanes_periodic(
            g.N,
            g.t,
            [dr * cfg.epsilon * c * c] * len(lanes),
            seed_mid,
        ),
    )
    init = eval_chebyshev(ops, S, cfg.cheb_coeffs, dr * cfg.cheb_lo, dr * cfg.cheb_hi)
    inv = inv_sqrt_newton_d2(
        ops,
        S,
        init,
        cfg.cheb_nr_iters,
        1.0 / (dr * cfg.inv_out_scale * cfg.inv_out_scale),
    )
    ops.bootstrap_hint(inv, ops.headroom(4))
    y = ops.mult(xs, inv)
    if gamma is not None:
        from perseus.impl.layout import lane_vec

        if tag is None:
            raise ValueError("rms_norm_per_head: gamma needs a mask tag")
        gvec = np.asarray(gamma, dtype=np.float64).ravel()
        if gvec.shape[0] == g.d_head_real:
            gvec = gamma_interleaved(gvec, g)
        y = rt.mult_mask(y, (tag, "gamma"), lambda: lane_vec(gvec, g.N, g.t))
    return y
