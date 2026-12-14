"""One DFlash speculative round on a lane-packed block (plaintext reference).

Block position 0 holds the last committed token and positions ``1 .. b-1`` hold
the public mask token, so under FHE the drafter input is the client's encrypted
embedding on token 0's lane plus a plaintext mask block: one plaintext add, no
extra ciphertext. The drafter and the target verify both run on the same
``b`` positions, which at ``b = 16`` fill one complex ciphertext.

Indices and acceptance follow ``dflash.model.dflash_generate``.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .geometry import DraftGeom, pack_rows


def block_token_ids(last_token: int, mask_token_id: int, block_size: int) -> np.ndarray:
    """``[last, mask, ..., mask]``: the drafter's noise-block token ids."""
    ids = np.full(block_size, mask_token_id, dtype=np.int64)
    ids[0] = last_token
    return ids


def block_positions(start: int, block_size: int) -> np.ndarray:
    """Absolute positions of the block; ``start`` indexes the last committed token."""
    return np.arange(start, start + block_size)


def drafter_positions(start: int, n_ctx: int, block_size: int) -> np.ndarray:
    """RoPE positions of the drafter's keys: ``n_ctx`` new context rows, then the block."""
    if n_ctx > start:
        raise ValueError(f"{n_ctx} context rows before position {start}")
    return np.arange(start - n_ctx, start + block_size)


def mask_block_slots(mask_embedding: np.ndarray, g: DraftGeom) -> list[np.ndarray]:
    """Plaintext slot vectors with the mask embedding on block tokens ``1 .. b-1``."""
    rows = np.repeat(np.asarray(mask_embedding, dtype=np.float64)[None], g.block_size, axis=0)
    rows[0] = 0.0
    return pack_rows(rows, g)


def token0_slots(embedding: np.ndarray, g: DraftGeom) -> np.ndarray:
    """Slot vector of the committed token alone (real chunk 0, lane 0): what the client encrypts."""
    v = np.zeros(g.N, dtype=np.complex128)
    v[np.arange(g.dim) * g.t] = np.asarray(embedding, dtype=np.float64)
    return v


def greedy_accept(block_ids: Sequence[int], posterior: Sequence[int]) -> tuple[int, int, int]:
    """``(accepted, bonus, produced)`` for one greedy round.

    ``block_ids[1:]`` are the drafts; ``posterior[i]`` is the target's argmax
    after block position ``i``. Drafts are accepted while they match; the
    target's next argmax is the bonus. ``produced = accepted + 1`` is the entry
    DFlash appends to ``acceptance_lengths``.
    """
    block_ids = np.asarray(block_ids)
    posterior = np.asarray(posterior)
    if posterior.shape[0] != block_ids.shape[0]:
        raise ValueError(f"posterior {posterior.shape[0]} != block {block_ids.shape[0]}")
    match = block_ids[1:] == posterior[:-1]
    accepted = int(np.cumprod(match).sum())
    return accepted, int(posterior[accepted]), accepted + 1


def tokens_per_round(acceptance_lengths: Sequence[int]) -> float:
    """DFlash's τ: mean committed tokens per round (accepted drafts + bonus)."""
    return float(np.mean(acceptance_lengths)) if len(acceptance_lengths) else float("nan")


def full_block_rate(acceptance_lengths: Sequence[int], block_size: int) -> float:
    """Fraction of rounds where every draft was accepted (the block was the limit)."""
    if not len(acceptance_lengths):
        return float("nan")
    return float(np.mean(np.asarray(acceptance_lengths) >= block_size))
