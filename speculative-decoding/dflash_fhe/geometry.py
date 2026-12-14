"""Cachemir lane geometry for a DFlash draft block.

Head-interleaved feature layout (Perseus / Cachemir)::

    feature index r = j * H + h          # head-dim j, head h
    slot            = r * t + lane       # token lane

so head ``h``'s ``d_head`` features sit on slots ``j * tH + h * t + lane`` and a
rotate-and-sum with stride ``tH`` reduces inside one head without mixing heads or
lanes.

At Llama-3.1-8B with ``N = 32768``, ``hid = 4096`` gives ``t = 8``. Complex
Cachemir holds two chunks per ciphertext (real chunk 0, imaginary chunk 1), so
one ciphertext carries ``2t = 16`` tokens. A 16-token DFlash block (the committed
token plus 15 drafts) fills it exactly; the nonlinear sites (SiLU, Softmax,
RMSNorm, bootstrap) run once over that ciphertext instead of 16 times over 16
decode streams.

Perseus pairs real lane ``l`` with imaginary lane ``l`` and runs one linear per
pair, so any block from ``t`` to ``2t`` tokens pays the same norm, linear and MLP
bill: one hidden-width ciphertext, ``t`` linear pairs, ``t / tp_E`` MLP
ciphertexts. Attention splits the ciphertext back into its real chunks and runs
Softmax per query chunk, so ``t + 1 .. 2t`` is fully flat and ``b <= t`` saves
the second query chunk (``perseus_sites``).
"""
from __future__ import annotations

import dataclasses
import math
from typing import Iterable

import numpy as np


@dataclasses.dataclass(frozen=True)
class DraftGeom:
    """Slot geometry for one draft block under Cachemir packing."""

    N: int
    hid: int
    dim: int
    H: int
    H_real: int
    E: int
    E_real: int
    block_size: int
    head_real: int = 0

    @property
    def t(self) -> int:
        return self.N // self.hid

    @property
    def tH(self) -> int:
        return self.t * self.H

    @property
    def d_head(self) -> int:
        return self.hid // self.H

    @property
    def d_head_real(self) -> int:
        return self.head_real or self.dim // self.H_real

    @property
    def n_chunks(self) -> int:
        return (self.block_size + self.t - 1) // self.t

    @property
    def n_ciphertexts(self) -> int:
        """Complex Cachemir: two real chunks per ciphertext."""
        return (self.n_chunks + 1) // 2

    @property
    def n_drafts(self) -> int:
        """Drafted positions: block position 0 is the last committed token."""
        return self.block_size - 1

    @property
    def tp_E(self) -> int:
        """Lanes per ciphertext in the MLP-intermediate layout."""
        return self.N // self.E

    @property
    def n_pairs(self) -> int:
        """Perseus ``Chunks.n_pairs``: filled lanes of the real chunks."""
        return sum(min(self.t, self.block_size - 2 * c * self.t) for c in range(self.n_ciphertexts))

    def feature_index(self, head_dim: int, head: int) -> int:
        return head_dim * self.H + head

    def slot(self, head_dim: int, head: int, lane: int) -> int:
        return self.feature_index(head_dim, head) * self.t + lane


DFLASH_LLAMA_TRAIN_BLOCK = 10
"""``block_size`` in ``z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat``'s config."""


def max_block_one_ct(t: int) -> int:
    """Largest block one complex ciphertext holds: real + imaginary chunk."""
    return 2 * t


def llama31_8b(block_size: int = 16, N: int = 32768, E_real: int = 14336) -> DraftGeom:
    """Llama-3.1-8B hidden layout with a lane-packed block (target verify by default)."""
    return DraftGeom(
        N=N,
        hid=4096,
        dim=4096,
        H=32,
        H_real=32,
        E=16384,
        E_real=E_real,
        block_size=block_size,
    )


def dflash_llama31_drafter(block_size: int = 16, N: int = 32768) -> DraftGeom:
    """The DFlash Llama-3.1-8B drafter (Qwen3-style, intermediate 12288, padded to 16384)."""
    return llama31_8b(block_size=block_size, N=N, E_real=12288)


def pack_cost(g: DraftGeom) -> dict:
    """Compare independent decode streams vs lane-packed draft block.

    Nonlinear work (Softmax, SiLU, RMSNorm, bootstrap) dominates FHE decode and
    is paid **per ciphertext**. Independent streams pay once per draft token;
    lane packing pays once per packed ciphertext that holds the block.
    """
    streams = g.block_size
    packed = g.n_ciphertexts
    return {
        "block_size": g.block_size,
        "drafts": g.n_drafts,
        "lanes_per_ct": g.t,
        "chunks": g.n_chunks,
        "packed_ciphertexts": packed,
        "decode_streams": streams,
        "nonlinear_share": streams / packed,
        "idle_lanes_last_chunk": g.n_chunks * g.t - g.block_size,
        "idle_lanes": packed * max_block_one_ct(g.t) - g.block_size,
        "fits_one_complex_ct": packed == 1,
    }


def perseus_sites(g: DraftGeom) -> dict:
    """Per-layer ciphertext counts of Perseus's prefill path on this block.

    ``hidden_cts``: RMSNorm / residual / q,k-norm sites (``Chunks.n_ct``).
    ``linear_pairs``: decode linears per weight (``dense_linear`` runs one per pair).
    ``mlp_cts``: SiLU / GLU sites (``dense_linear`` packs ``tp_E`` pairs per output).
    ``query_chunks``: Softmax runs once per query chunk.
    """
    return {
        "hidden_cts": g.n_ciphertexts,
        "linear_pairs": g.n_pairs,
        "mlp_cts": -(-g.n_pairs // g.tp_E),
        "query_chunks": g.n_chunks,
    }


def round_units(g: DraftGeom, w_hidden: float = 1.0, w_linear: float = 1.0, w_mlp: float = 1.0,
                w_softmax: float = 1.0) -> float:
    """Relative per-layer cost of one packed forward (weights per site ciphertext / pair)."""
    s = perseus_sites(g)
    return (w_hidden * s["hidden_cts"] + w_linear * s["linear_pairs"] + w_mlp * s["mlp_cts"]
            + w_softmax * s["query_chunks"])


def choose_block(tokens_per_round: dict[int, float], geom=dflash_llama31_drafter, **weights) -> int:
    """Block minimizing packed round cost per committed token.

    ``tokens_per_round[b]`` is DFlash's mean ``acceptance_lengths`` at block ``b``
    (accepted drafts + bonus). Draft and verify forwards share the block, so
    both scale with the same ``round_units``.
    """
    return min(tokens_per_round, key=lambda b: (round_units(geom(b), **weights) / tokens_per_round[b], -b))


def pack_rows(rows: np.ndarray, g: DraftGeom) -> list[np.ndarray]:
    """Pack ``(T, dim)`` draft rows into complex Cachemir slot vectors.

    Chunk ``k`` uses lanes ``0 ..`` of tokens ``k*t ..``; ciphertext ``c`` stores
    chunk ``2c`` in the real part and chunk ``2c+1`` in the imaginary part
    (Perseus ``prefill.prompt_slots``).
    """
    rows = np.asarray(rows, dtype=np.float64)
    if rows.ndim != 2 or rows.shape[0] != g.block_size or rows.shape[1] != g.dim:
        raise ValueError(f"expected rows ({g.block_size}, {g.dim}), got {rows.shape}")
    out = []
    idx = np.arange(g.dim) * g.t
    for c in range(g.n_ciphertexts):
        v = np.zeros(g.N, dtype=np.complex128)
        for half in (0, 1):
            chunk = 2 * c + half
            if chunk >= g.n_chunks:
                continue
            lo = chunk * g.t
            hi = min(g.block_size, lo + g.t)
            for lane, p in enumerate(range(lo, hi)):
                v[idx + lane] += (1j if half else 1.0) * rows[p]
        out.append(v)
    return out


def unpack_rows(cts: Iterable[np.ndarray], g: DraftGeom) -> np.ndarray:
    """Inverse of ``pack_rows``."""
    rows = np.zeros((g.block_size, g.dim))
    idx = np.arange(g.dim) * g.t
    for c, v in enumerate(cts):
        v = np.asarray(v)
        for half, part in ((0, v.real), (1, v.imag)):
            chunk = 2 * c + half
            if chunk >= g.n_chunks:
                continue
            lo = chunk * g.t
            hi = min(g.block_size, lo + g.t)
            for lane, p in enumerate(range(lo, hi)):
                rows[p] = part[idx + lane]
    return rows


def head_cols(g: DraftGeom, head: int) -> list[int]:
    """Feature indices of one attention head in the interleaved layout."""
    return [j * g.H + head for j in range(g.d_head_real)]


def gamma_interleaved(gamma_head: np.ndarray, g: DraftGeom) -> np.ndarray:
    """Broadcast a length-``d_head`` Qwen3 ``q_norm``/``k_norm`` weight across heads."""
    gamma_head = np.asarray(gamma_head, dtype=np.float64).ravel()
    if gamma_head.shape[0] != g.d_head_real:
        raise ValueError(f"gamma length {gamma_head.shape[0]} != d_head {g.d_head_real}")
    out = np.zeros(g.hid)
    for h in range(g.H_real):
        for j, w in enumerate(gamma_head):
            out[j * g.H + h] = w
    return out


def expected_tokens_per_round(tau: float) -> float:
    """Committed tokens per speculative round: accepted draft length + bonus.

    ``tau`` excludes the bonus (Taurus convention). DFlash's ``acceptance_lengths``
    already include it.
    """
    return 1.0 + float(tau)


def speedup_bound(tau: float, draft_frac: float, verify_factor: float = 1.0) -> float:
    """Rough end-to-end bound vs plain decode.

    ``draft_frac`` is drafting cost as a fraction of one target decode step when
    the draft block is lane-packed (shared nonlinear bill). ``verify_factor`` is
    the packed target-forward cost relative to one autoregressive step (Taurus
    measured ≈1 for a 16-candidate tree).
    """
    yield_ = expected_tokens_per_round(tau)
    round_cost = draft_frac + verify_factor
    return yield_ / round_cost


def slots_needed_for_block(block_size: int, t: int) -> int:
    return int(math.ceil(block_size / t)) * t
