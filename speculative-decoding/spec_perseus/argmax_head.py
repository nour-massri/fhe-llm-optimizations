"""Llama-3.1-8B next-token argmax by the TFHE tournament (perseus.impl.tfhe_select).

The LM head writes one logit tile per N vocabulary columns. Slot m of tile k holds column
k * N + cutmax_tile_col_of_slot(m), the same interleave decode_linear_output reads back
(hid 4096, N 32768: every slot carries a column). Vocab 128256 fills four tiles; the last
tile's tail is padding.

Padding slots stay 0. Valid slots are shifted by BIAS before the tournament so a padding 0
cannot win, and every compared difference stays inside the sign LUT's range R. The shift is
a public plaintext. The one-hot is read back through the same column map.

    python speculative-decoding/spec_perseus/argmax_head.py
"""
from __future__ import annotations

import time

import numpy as np

N = 32768
HID = 4096
VOCAB = 128256
# |logit| < BIAS and |logit_i - logit_j| < R, with the shift: valid slots sit in (0, R).
BIAS = 64.0
R = 128.0


def n_tiles(vocab: int = VOCAB, n: int = N) -> int:
    return (vocab + n - 1) // n


def tile_cols(k: int, n: int = N, hid: int = HID, vocab: int = VOCAB) -> np.ndarray:
    """Vocabulary column at each slot of tile k, or -1 for padding past `vocab`."""
    from perseus.impl.layout import cutmax_tile_col_of_slot
    col = k * n + cutmax_tile_col_of_slot(np.arange(n), hid, n)
    return np.where(col < vocab, col, -1)


def encode(logits, n: int = N, hid: int = HID, vocab: int = VOCAB, bias: float = BIAS):
    """Logit vector -> (tiles, valid masks, column maps). Valid slots are shifted by `bias`."""
    logits = np.asarray(logits, dtype=np.float64).ravel()
    if logits.shape[0] != vocab:
        raise ValueError(f"encode: {logits.shape[0]} logits, vocabulary is {vocab}")
    if bias and (float(np.abs(logits).max()) >= bias or float(np.ptp(logits)) >= R):
        raise ValueError(f"encode: logits outside (-{bias}, {bias}) with range < {R}")
    cols, tiles, valid = [], [], []
    for k in range(n_tiles(vocab, n)):
        c = tile_cols(k, n, hid, vocab)
        cols.append(c)
        ok = c >= 0
        tiles.append(np.where(ok, logits[np.maximum(c, 0)] + bias, 0.0))
        valid.append(ok)
    return tiles, valid, cols


def pack_hidden(hidden, n: int = N, hid: int = HID) -> np.ndarray:
    """One token's hidden state in the decode layout: feature i at slot i * (n / hid)."""
    from perseus.impl.layout import lane_vec
    h = np.asarray(hidden, dtype=np.float64).ravel()
    if h.shape[0] != hid:
        raise ValueError(f"pack_hidden: {h.shape[0]} features, hid is {hid}")
    return lane_vec(h, n, n // hid)


def lm_head_tiles(rt, hidden, weight):
    """Final hidden state -> one logit tile per vocabulary block, through the cachemir LM head.

    `hidden` is packed with `pack_hidden`. `weight` is (hid, vocab), the tied embedding or
    `lm_head` already scaled by the final norm. `rt` has `.ops` and `.dims`.
    """
    from perseus.impl.linear import EncodedLinear, linear
    n, hid = rt.dims.N, rt.dims.hid
    if weight.shape[0] != hid:
        raise ValueError(f"lm_head_tiles: weight rows {weight.shape[0]}, hid {hid}")
    vocab = int(weight.shape[1])
    tiles = []
    for k in range(n_tiles(vocab, n)):
        c0 = k * n
        block = np.zeros((hid, n))
        cols = np.asarray(weight[:, c0:min(c0 + n, vocab)], dtype=np.float64)
        block[:, :cols.shape[1]] = cols
        tiles.append(linear(rt, hidden, EncodedLinear.encode(block, n, hid, n)))
    return tiles


def feature_linear(rt, hidden, matrix):
    """``y = x @ matrix`` for a square feature map (the residual un-rotation). Output stays lane-packed."""
    from perseus.impl.linear import EncodedLinear, linear
    n, hid = rt.dims.N, rt.dims.hid
    m = np.asarray(matrix, dtype=np.float64)
    if m.shape != (hid, hid):
        raise ValueError(f"feature_linear: {m.shape}, hid is {hid}")
    return linear(rt, hidden, EncodedLinear.encode(m, n, hid, hid))


def final_norm(ops, hidden, gamma, eps: float, n: int, t: int, dim: int, offset: float = 0.0, iters: int = 8):
    """RMSNorm of one decode-layout token: x * (offset + gamma) / sqrt(mean(x^2) + eps).

    The sum of squares is a rotate-and-sum, and 1/sqrt is Newton from the seed 1, the same
    iteration the encrypted norm uses. `hidden` is nonzero only on lane 0.
    """
    from perseus.impl.poly import inv_sqrt_newton_d2
    g = float(offset) + np.asarray(gamma, dtype=np.float64).ravel()
    if g.shape[0] != dim:
        raise ValueError(f"final_norm: gamma {g.shape[0]}, dim {dim}")
    var = ops.add(ops.mult(ops.rotate_and_sum(ops.square(hidden), 1, n), 1.0 / dim), float(eps))
    inv = inv_sqrt_newton_d2(ops, var, np.ones(n), int(iters))
    packed = np.zeros(n)
    packed[np.arange(dim) * t] = g
    return ops.mult(ops.mult(hidden, inv), packed)


def lane_to_token(ops, chunk, ell: int, n: int, t: int, dim: int):
    """Token lane `ell` of a chunk (feature i at slot i * t + ell) moved onto lane 0, other lanes cleared."""
    shifted = ops.rotate(np.asarray(chunk, dtype=np.float64), int(ell))
    mask = np.zeros(n)
    mask[np.arange(dim) * t] = 1.0
    return ops.mult_pt(shifted, mask, kind="mask")


def select_blocked(rt, xs, ch, blocks, weight, **kw):
    """Greedy token at each position of a channel-blocked hidden state.

    `xs` is `blocked_slots` / `encode_blocked`: ciphertext g, channel block k. Each position is
    gathered into the decode layout by `blocked.token_of`, then the LM head and the tournament.
    """
    from perseus.impl.blocked import token_of as gather
    n, hid = blocks.d.N, blocks.d.hid
    vocab = int(weight.shape[1])
    gamma, eps, offset = kw.get("gamma"), kw.get("eps", 1e-5), kw.get("offset", 0.0)
    out = []
    for p in range(ch.T):
        hidden = np.real(np.asarray(gather(rt, xs, ch, blocks, p)))
        if kw.get("rotation") is not None:
            hidden = np.real(np.asarray(feature_linear(rt, hidden, kw["rotation"])))
        if gamma is not None:
            hidden = final_norm(rt.ops, hidden, gamma, eps, n, n // hid, hid, offset)
        logits = read_logits(lm_head_tiles(rt, hidden, weight), n, hid, vocab)
        oh, cols = argmax_onehot(rt.ops, logits, n=n, hid=hid, vocab=vocab, fine=kw.get("fine", 512))
        out.append(token_of(decode_onehot(oh, cols, vocab)))
    return out


def select_packed(rt, chunk, n_pos: int, weight, **kw):
    """Greedy token for each of the first `n_pos` lanes of one real chunk, through the LM head and the tournament."""
    n, hid = rt.dims.N, rt.dims.hid
    t = n // hid
    if not 0 < n_pos <= t:
        raise ValueError(f"select_packed: {n_pos} positions, a chunk holds {t}")
    vocab = int(weight.shape[1])
    out = []
    for ell in range(n_pos):
        hidden = lane_to_token(rt.ops, chunk, ell, n, t, hid)
        logits = read_logits(lm_head_tiles(rt, hidden, weight), n, hid, vocab)
        oh, cols = argmax_onehot(rt.ops, logits, n=n, hid=hid, vocab=vocab, fine=kw.get("fine", 512))
        out.append(token_of(decode_onehot(oh, cols, vocab)))
    return out


def read_logits(tiles, n: int, hid: int, vocab: int) -> np.ndarray:
    """Logit tiles -> the vocabulary vector `decode_linear_output` reads."""
    from perseus.impl.layout import decode_linear_output
    return np.concatenate([decode_linear_output(np.real(np.asarray(t)), n, hid, n) for t in tiles])[:vocab]


def argmax_onehot(ops, logits, **kw):
    """One-hot tiles of the argmax. `ops` is NumpyOps (mirror) or the FHE ops."""
    from perseus.impl import tfhe_select as sel
    tiles, valid, cols = encode(logits, **{k: v for k, v in kw.items() if k in ("n", "hid", "vocab", "bias")})
    return sel.argmax(ops, tiles, valid, R=kw.get("R", R), fine=kw.get("fine", 512)), cols


def decode_onehot(tiles, cols, vocab: int = VOCAB) -> np.ndarray:
    """One-hot tiles -> a vocabulary vector (0 on the padding columns)."""
    v = np.zeros(vocab)
    for c, o in zip(cols, tiles):
        ok = c >= 0
        v[c[ok]] = np.real(np.asarray(o))[ok]
    return v


def token_of(onehot) -> int:
    return int(np.argmax(onehot))


def onehot_tiles(token: int, cols) -> list[np.ndarray]:
    """A vocabulary one-hot in the LM-head tile layout."""
    tiles = []
    for c in cols:
        t = np.zeros(len(c))
        hit = np.flatnonzero(c == int(token))
        if len(hit):
            t[int(hit[0])] = 1.0
        tiles.append(t)
    return tiles


def same_token(ops, a_tiles, b_tiles, cols):
    """1 in every slot when the two one-hots name the same token, else 0.

    The dot product of the tiles, masked to real vocabulary columns and summed. A public
    layout: no decryption, and the bit stays encrypted when `ops` is the FHE ops.
    """
    total = None
    for a, b, c in zip(a_tiles, b_tiles, cols):
        masked = ops.mult_pt(ops.mult(a, b), (c >= 0).astype(np.float64), kind="mask")
        s = ops.rotate_and_sum(masked, 1, len(c))
        total = s if total is None else ops.add(total, s)
    return total


def prefix_mask(ops, matches):
    """`matches[i]` is the encrypted bit 'draft i equals the target argmax'. Returns the
    running prefix: position i stays accepted only while every draft up to i matched."""
    out, live = [], matches[0]
    out.append(live)
    for m in matches[1:]:
        live = ops.mult(live, m)
        out.append(live)
    return out


def _slot0(x) -> float:
    return float(np.real(np.asarray(x)).reshape(-1)[0])


# Larger than a pre-softmax score. A rejected position gets this bias, so its softmax weight
# vanishes and the cache can keep the row without the server learning that it was rejected.
BIAS_SCORE = 64.0


def commit_bias(ops, prefix):
    """Additive attention bias of an acceptance prefix. `prefix[j]` is the encrypted bit (1 in
    every slot, or a plaintext scalar) that position j is still on the accepted prefix."""
    out = []
    for bit in prefix:
        shifted = ops.add(bit, -1.0) if not isinstance(bit, (int, float, np.floating)) else float(bit) - 1.0
        out.append(ops.mult(shifted, BIAS_SCORE) if not isinstance(shifted, float) else shifted * BIAS_SCORE)
    return out


def softmax(scores):
    z = np.exp(np.asarray(scores, dtype=np.float64) - np.max(scores))
    return z / z.sum()


def accept_prefix(draft_ids, target_ids) -> int:
    """Greedy acceptance: how many leading drafts equal the target's argmax at that position.

    `target_ids[i]` is the token the target assigns after block position i, and `draft_ids[i]`
    is the draft sitting at position i + 1 (spec.accept with r = 1: the block is the committed
    token plus drafts, and acceptance starts by checking the first draft against the committed
    position's argmax).
    """
    n = 0
    for d, t in zip(draft_ids, target_ids):
        if int(d) != int(t):
            break
        n += 1
    return n


class ArgmaxNet:
    """One capturable stage: four logit tiles in, the TFHE-tournament one-hot out.

    The interface is what `perseus.examples.resnet.impl.ResnetImpl` drives (encode, stages,
    rotations), so the same CPU twin that captures a GPT-2 head captures this one.
    """

    def __init__(self):
        _tiles, valid, cols = encode(np.zeros(VOCAB))
        self.valid, self.cols = valid, cols

    def encode(self, logits):
        tiles, valid, cols = encode(logits)
        self.valid, self.cols = valid, cols
        return tiles

    def stages(self):
        valid = self.valid

        def stage(ops, xs):
            from perseus.impl import tfhe_select as sel
            return sel.argmax(ops, xs, valid, R=R)

        return [("argmax", stage)]

    def rotations(self):
        from perseus.impl.ops import NumpyOps
        steps = set()

        class Rec(NumpyOps):
            def rotate(self, a, k):
                steps.add(int(k) % N)
                return super().rotate(a, k)

            def rotate_many(self, a, ks):
                return [self.rotate(a, k) for k in ks]

            def rotate_and_sum(self, a, start, stop):
                g, sign = abs(int(start)), (1 if int(start) > 0 else -1)
                while g < stop:
                    steps.add((sign * g) % N)
                    g *= 2
                return super().rotate_and_sum(a, start, stop)

        logits = np.zeros(VOCAB)
        logits[0] = 1.0
        argmax_onehot(Rec(), logits)
        return sorted(steps - {0})


def twin(logits, capture=None):
    """The argmax on the CPU ciphertext twin. Returns the decrypted one-hot over the vocabulary."""
    from perseus.examples.gpt2 import env
    from perseus.examples.resnet.impl import ResnetImpl
    from perseus.impl import fakecap
    from perseus.impl.layout import Dims
    env.export_env(None, chain="n32", CKKS_COMPLEX="1", AUTO_BTS_LEVEL="50")
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", "AUTO_BTS_LEVEL": "50"})
    net = ArgmaxNet()
    _fhe, inf = fakecap.make_session(Dims.gpt2(), set(net.rotations()), limit=50, bts_out=32)
    model = ResnetImpl(inf, net, core=fakecap.core)
    if capture:
        model.set_capture(capture)
    xs, _ch, _rec = model.prefill(np.asarray(logits, dtype=np.float64))
    decrypted = [np.real(model.rt.ops.decrypt_slots_complex(c)) for c in xs]
    return decode_onehot(decrypted, net.cols)


def _check(logits, ops):
    t0 = time.time()
    tiles, cols = argmax_onehot(ops, logits)
    v = decode_onehot(tiles, cols)
    dt = time.time() - t0
    rounded = np.rint(v)
    ok = bool(np.abs(v - rounded).max() < 1e-6 and rounded.sum() == 1 and rounded.min() >= 0)
    got, ref = token_of(v), int(np.argmax(logits))
    return ok, got == ref, got, ref, dt


def main():
    from perseus.impl.layout import decode_linear_output
    from perseus.impl.ops import NumpyOps
    rng = np.random.default_rng(0)
    ops = NumpyOps()
    # the slot map is what the LM head's decode reads
    lg = rng.normal(size=VOCAB)
    tiles, _valid, cols = encode(lg, bias=0.0)
    back = np.concatenate([decode_linear_output(t, N, HID, N) for t in tiles])[:VOCAB]
    if not np.allclose(back, lg):
        raise SystemExit(f"slot map disagrees with decode_linear_output (max {np.abs(back - lg).max():.3g})")
    print(f"[argmax] slot map matches decode_linear_output on {VOCAB} columns", flush=True)
    results = []
    for i in range(2):
        logits = rng.normal(0.0, 4.0, VOCAB)
        winner = int(rng.integers(0, VOCAB))
        logits[winner] = logits.max() + 8.0
        ok, agree, got, ref, dt = _check(logits, ops)
        results.append((ok, agree, got, ref, dt))
        print(f"[argmax] case {i}: valid {ok} got {got} ref {ref} agree {agree} {dt:.2f}s", flush=True)
    # acceptance over a block: each position's argmax is the target, the draft is that token or a flip
    drafts, targets = [], []
    for i, (ok, agree, got, ref, _dt) in enumerate(results):
        drafts.append(ref if i == 0 else ref + 1)
        targets.append(ref)
    acc = accept_prefix(drafts, targets)
    print(f"[argmax] accept_prefix {acc} (expected 1)", flush=True)
    _tiles, _valid, cols = encode(np.zeros(VOCAB))
    bits = [_slot0(p) for p in prefix_mask(ops, [
        same_token(ops, onehot_tiles(d, cols), onehot_tiles(t, cols), cols)
        for d, t in ((10, 10), (20, 20), (30, 31))
    ])]
    print(f"[argmax] encrypted prefix bits {[round(b, 6) for b in bits]} (expected [1, 1, 0])", flush=True)
    if not all(ok and agree for ok, agree, *_ in results) or acc != 1 or not np.allclose(bits, [1, 1, 0]):
        raise SystemExit("[argmax] FAIL")
    # the commit keeps every cache row and adds this bias at the next attention
    matches = [
        same_token(ops, onehot_tiles(d, cols), onehot_tiles(t, cols), cols)
        for d, t in ((10, 10), (20, 20), (30, 31), (40, 40))
    ]
    bias = [_slot0(b) for b in commit_bias(ops, prefix_mask(ops, matches))]
    scores = rng.normal(size=len(bias))
    masked = softmax(scores + bias)
    kept = softmax(scores[:2])
    if not (np.allclose(bias, [0, 0, -BIAS_SCORE, -BIAS_SCORE]) and np.allclose(masked[:2], kept, atol=1e-8)
            and masked[2:].max() < 1e-8):
        raise SystemExit(f"[argmax] commit bias failed: {bias} tail {masked[2:].max()}")
    print(f"[argmax] commit bias {bias[:4]} ; rejected softmax mass {masked[2:].sum():.2e}", flush=True)
    from types import SimpleNamespace
    from perseus.impl.layout import Dims
    n, hid, vocab = 128, 16, 200
    rt = SimpleNamespace(ops=ops, dims=Dims(n, hid, hid, 1, 1, hid, hid))
    hidden = rng.normal(size=hid)
    weight = rng.normal(scale=0.05, size=(hid, vocab))
    # the sign LUT's grid resolves logit gaps above about R / (2048 * 1.9) ≈ 0.033
    weight[:, 50] = 0.0
    weight[0, 50] = 8.0
    hidden[0] = 1.0
    ref = hidden @ weight
    got = read_logits(lm_head_tiles(rt, pack_hidden(hidden, n, hid), weight), n, hid, vocab)
    if not np.allclose(got, ref, atol=1e-8):
        raise SystemExit(f"[argmax] head logits err {np.abs(got - ref).max():.3g}")
    oh, cols_s = argmax_onehot(ops, got, n=n, hid=hid, vocab=vocab, fine=0)
    tok = token_of(decode_onehot(oh, cols_s, vocab))
    if not np.allclose(got, ref, atol=1e-8) or tok != int(np.argmax(ref)):
        raise SystemExit(f"[argmax] head chain failed: logit err {np.abs(got - ref).max():.3g} tok {tok} ref {int(np.argmax(ref))}")
    print(f"[argmax] head -> argmax token {tok} logit err {np.abs(got - ref).max():.2e}", flush=True)
    t = n // hid
    winners = [3, 17, 40, 90]
    packed_w = rng.normal(scale=0.02, size=(hid, vocab))
    rows = np.zeros((len(winners), hid))
    for ell, tok_i in enumerate(winners):
        packed_w[:, tok_i] = 0.0
        packed_w[ell, tok_i] = 8.0
        rows[ell, ell] = 1.0
    chunk = np.zeros(n)
    for ell, row in enumerate(rows):
        chunk[np.arange(hid) * t + ell] = row
    picked = select_packed(rt, chunk, len(winners), packed_w, fine=0)
    if picked != winners:
        raise SystemExit(f"[argmax] packed select {picked} != {winners}")
    print(f"[argmax] packed chunk lanes -> {picked}", flush=True)
    from perseus.impl.blocked import Blocks, blocked_slots
    from perseus.impl.prefill import Chunks

    class _Rt:
        def __init__(self, ops, dims):
            self.ops, self.dims = ops, dims

        def mult_mask(self, ct, key, build):
            return self.ops.mult_pt(ct, build(), kind="mask")

    bd = Dims(n, 32, 32, 4, 4, n, n)
    blocks = Blocks(bd, nch=16)
    chb = Chunks(4, blocks.t)
    brows = np.zeros((4, 32))
    bw = rng.normal(scale=0.02, size=(32, vocab))
    want = [5, 11, 28, 60]
    for p, tok_i in enumerate(want):
        brows[p, p] = 1.0
        bw[:, tok_i] = 0.0
        bw[p, tok_i] = 8.0
    brt = _Rt(ops, bd)
    gamma = rng.uniform(0.8, 1.2, size=32)
    eps = 1e-5
    rot, _ = np.linalg.qr(rng.normal(size=(32, 32)))
    got_b = select_blocked(brt, blocked_slots(brows @ rot, chb, blocks), chb, blocks, bw, fine=0,
                           gamma=gamma, eps=eps, rotation=rot.T)
    rms = np.sqrt((brows * brows).mean(1) + eps)
    normed = brows * gamma / rms[:, None]
    ref_toks = [int(np.argmax(normed[p] @ bw)) for p in range(4)]
    if got_b != ref_toks:
        raise SystemExit(f"[argmax] normed blocked select {got_b} != {ref_toks}")
    if got_b != want:
        raise SystemExit(f"[argmax] blocked select {got_b} != {want}")
    print(f"[argmax] blocked positions -> {got_b}", flush=True)
    print("[argmax] OK", flush=True)


if __name__ == "__main__":
    main()
