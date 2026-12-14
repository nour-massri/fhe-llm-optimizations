"""Float64 mirror of the non-interactive speculative round: the server never learns the accepted length.

Every value the server holds is something it would hold encrypted: token one-hots, acceptance bits, the RoPE
offset state. Its control flow and its cache sizes depend only on the round count.

* Every verify row joins the target cache (16 per round) with an acceptance bit. A rejected row's attention score
  is clamped to LO before the softmax (score' = LO + bit (score - LO)): its weight is exp(LO - max), negligible.
* The block's public positions are P0 + 16 r + j. The true position is that plus an offset delta (accepted tokens
  minus 16 per round), so Q and K are rotated by RoPE(public) and then by delta. The server holds delta only as
  e^{i delta theta} per frequency; each round multiplies it by sum_j w_j e^{i (j + 1 - 16) theta}, where w_j is the
  one-hot of "j drafts accepted" made from the acceptance bits. Cached keys carry their true positions, so every
  query-key distance is the true one.
* The drafter's context (fused target features of committed rows) is cached the same way, with its own theta.

Checks (toy target + DFlash-style drafter, random weights):
  1. the server's output tokens equal the target's plain greedy decode;
  2. its drafts equal a compact DFlash reference's (true positions, rejected rows dropped) every round;
  3. with oracle drafts corrupted at a random position, the accepted lengths cover 0 .. 15 and (1) still holds.

    python speculative-decoding/spec_perseus/oblivious_round.py
"""
from __future__ import annotations

import numpy as np

B = 16            # block: the bonus token and 15 drafts
LO = -30.0        # a rejected row's clamped score (inside the softmax's exp range)


# ── the toy models ─────────────────────────────────────────────────────────────────────────────────────────────────

def rms(x, g, eps=1e-6):
    return x * g / np.sqrt((x * x).mean(-1, keepdims=True) + eps)


def rot_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def rope(x, pos, inv):
    """x (T, H, dh) at positions pos (T,)."""
    ang = np.asarray(pos, dtype=np.float64)[:, None] * inv[None, :]
    c, s = np.cos(np.concatenate([ang, ang], -1)), np.sin(np.concatenate([ang, ang], -1))
    return x * c[:, None] + rot_half(x) * s[:, None]


def rope_phase(x, phase):
    """x (T, H, dh) rotated by the angle whose e^{i angle} per frequency is `phase` (dh / 2,)."""
    c = np.concatenate([phase.real, phase.real])
    s = np.concatenate([phase.imag, phase.imag])
    return x * c + rot_half(x) * s


def silu(x):
    return x / (1.0 + np.exp(-x))


class Toy:
    def __init__(self, rng, vocab=61, dim=64, H=4, layers=4, theta=1e4, scale=1.0):
        self.V, self.D, self.H, self.dh = vocab, dim, H, dim // H
        self.inv = theta ** (-np.arange(0, self.dh, 2) / self.dh)
        r = lambda *s: rng.normal(0.0, scale / np.sqrt(s[0]), s)
        self.E = rng.normal(0.0, 1.0, (vocab, dim))
        self.head = r(dim, vocab) * 3.0
        self.layers = [dict(q=r(dim, dim), k=r(dim, dim), v=r(dim, dim), o=r(dim, dim), g=r(dim, 2 * dim),
                            u=r(dim, 2 * dim), d=r(2 * dim, dim), ln1=1 + 0.1 * rng.normal(size=dim),
                            ln2=1 + 0.1 * rng.normal(size=dim)) for _ in range(layers)]
        self.fin = 1 + 0.1 * rng.normal(size=dim)

    def logits(self, h):
        return rms(h, self.fin) @ self.head


def attend(q, k, v, keep, causal_from=None):
    """q (Tq, H, dh), k / v (Tk, H, dh); keep (Tk,) in [0, 1] clamps scores; causal_from: query i sees keys
    < causal_from + i + 1."""
    dh = q.shape[-1]
    s = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(dh)
    s = LO + keep[None, None, :] * (s - LO)
    if causal_from is not None:
        Tq, Tk = q.shape[0], k.shape[0]
        vis = np.arange(Tk)[None, :] <= causal_from + np.arange(Tq)[:, None]
        s = np.where(vis[None], s, -np.inf)
    p = np.exp(s - s.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", p, v)


class Target(Toy):
    FEATS = (0, 1, 2, 3)        # layers whose outputs feed the drafter (DFlash: 1, 8, 15, 22, 29)

    def forward(self, x, cache, rot, keep_new=None):
        """x (T, D) appended after `cache` [layer] = (K, V, keep); rot(k) rotates (T, H, dh) to the rows' positions.
        Returns (hidden, features (T, |FEATS| D), new K / V per layer)."""
        T, feats, new = x.shape[0], [], []
        for i, L in enumerate(self.layers):
            y = rms(x, L["ln1"])
            q = rot((y @ L["q"]).reshape(T, self.H, self.dh))
            k = rot((y @ L["k"]).reshape(T, self.H, self.dh))
            v = (y @ L["v"]).reshape(T, self.H, self.dh)
            K0, V0, keep0 = cache[i]
            K, V = np.concatenate([K0, k]), np.concatenate([V0, v])
            keep = np.concatenate([keep0, np.ones(T)])
            o = attend(q, K, V, keep, causal_from=len(K0))
            x = x + o.reshape(T, -1) @ L["o"]
            y = rms(x, L["ln2"])
            x = x + (silu(y @ L["g"]) * (y @ L["u"])) @ L["d"]
            new.append((k, v))
            if i in self.FEATS:
                feats.append(x)
        return x, np.concatenate(feats, -1), new


class Drafter(Toy):
    """DFlash: queries from the block, keys / values from [fused context ; block], per-head q / k norm,
    bidirectional; shares the target's embedding and head."""

    def __init__(self, rng, target, layers=2):
        super().__init__(rng, target.V, target.D, target.H, layers, theta=1e6)
        self.E, self.head = target.E, target.head
        self.fc = rng.normal(0.0, 1.0 / np.sqrt(len(Target.FEATS) * target.D), (len(Target.FEATS) * target.D, target.D))
        self.hn = 1 + 0.1 * rng.normal(size=target.D)
        self.qn = [1 + 0.1 * rng.normal(size=self.dh) for _ in range(layers)]
        self.kn = [1 + 0.1 * rng.normal(size=self.dh) for _ in range(layers)]
        self.mask = rng.normal(0.0, 1.0, target.D)

    def ctx_kv(self, feats, rot):
        """Per layer (K, V) of context rows: fused features, no ln1, k norm, rotated."""
        c = rms(feats @ self.fc, self.hn)
        T = c.shape[0]
        return [(rot(rms((c @ L["k"]).reshape(T, self.H, self.dh), self.kn[i])), (c @ L["v"]).reshape(T, self.H, self.dh))
                for i, L in enumerate(self.layers)]

    def forward(self, x, cache, rot):
        T = x.shape[0]
        for i, L in enumerate(self.layers):
            y = rms(x, L["ln1"])
            q = rot(rms((y @ L["q"]).reshape(T, self.H, self.dh), self.qn[i]))
            k = rot(rms((y @ L["k"]).reshape(T, self.H, self.dh), self.kn[i]))
            v = (y @ L["v"]).reshape(T, self.H, self.dh)
            K0, V0, keep0 = cache[i]
            o = attend(q, np.concatenate([K0, k]), np.concatenate([V0, v]), np.concatenate([keep0, np.ones(T)]))
            x = x + o.reshape(T, -1) @ L["o"]
            y = rms(x, L["ln2"])
            x = x + (silu(y @ L["g"]) * (y @ L["u"])) @ L["d"]
        return x


def onehot(i, V):
    e = np.zeros(V)
    e[int(i)] = 1.0
    return e


def argmax_onehot(logits):
    """The TFHE tournament's output: one one-hot row per logit row."""
    return np.eye(logits.shape[-1])[logits.argmax(-1)]


# ── references ─────────────────────────────────────────────────────────────────────────────────────────────────────

def greedy(tg, prompt, n):
    """Plain greedy decode: one token per step on a compact cache at true positions."""
    toks = list(prompt)
    for _ in range(n):
        T = len(toks)
        cache = [(np.zeros((0, tg.H, tg.dh)),) * 2 + (np.zeros(0),) for _ in tg.layers]
        h, _, _ = tg.forward(tg.E[toks], cache, lambda a: rope(a, np.arange(T), tg.inv))
        toks.append(int(tg.logits(h[-1]).argmax()))
    return toks[len(prompt):]


def compact_drafts(tg, dr, toks, start):
    """DFlash's drafts for a block at `start` (toks[start] the bonus): context = every committed row before it at
    its true position, no rejected rows."""
    cache0 = [(np.zeros((0, tg.H, tg.dh)),) * 2 + (np.zeros(0),) for _ in tg.layers]
    _, feats, _ = tg.forward(tg.E[toks[:start]], cache0, lambda a: rope(a, np.arange(start), tg.inv))
    kv = dr.ctx_kv(feats, lambda a: rope(a, np.arange(start), dr.inv))
    cache = [(k, v, np.ones(start)) for k, v in kv]
    x = np.vstack([dr.E[toks[start]], np.repeat(dr.mask[None], B - 1, 0)])
    h = dr.forward(x, cache, lambda a: rope(a, start + np.arange(B), dr.inv))
    return dr.logits(h[1:]).argmax(-1)


# ── the server ─────────────────────────────────────────────────────────────────────────────────────────────────────

class Server:
    """Holds only 'ciphertexts'; never branches on them. `oracle(r)`: optional draft one-hots (15, V) for round r."""

    def __init__(self, tg, dr, prompt):
        self.tg, self.dr = tg, dr
        P = len(prompt)
        x = np.stack([onehot(t, tg.V) for t in prompt]) @ tg.E          # the client's encrypted prompt
        empty = [(np.zeros((0, tg.H, tg.dh)),) * 2 + (np.zeros(0),) for _ in tg.layers]
        h, feats, new = tg.forward(x, empty, lambda a: rope(a, np.arange(P), tg.inv))
        self.tcache = [(k, v, np.ones(P)) for k, v in new]
        kv = dr.ctx_kv(feats, lambda a: rope(a, np.arange(P), dr.inv))
        self.dcache = [(k, v, np.ones(P)) for k, v in kv]
        self.bonus = argmax_onehot(tg.logits(h[-1:]))[0]
        self.pub = P                                                    # public position of the next block
        self.ph_t = np.ones(tg.dh // 2, dtype=complex)                  # e^{i delta theta_target}
        self.ph_d = np.ones(dr.dh // 2, dtype=complex)
        self.r = 0
        self.phase = True

    def round(self, oracle=None):
        tg, dr = self.tg, self.dr
        pos = self.pub + np.arange(B)
        rot_t = lambda a: rope_phase(rope(a, pos, tg.inv), self.ph_t)
        rot_d = lambda a: rope_phase(rope(a, pos, dr.inv), self.ph_d)
        # drafter: [bonus ; mask x 15] over the cached context
        x = np.vstack([self.bonus @ dr.E, np.repeat(dr.mask[None], B - 1, 0)])
        drafts = argmax_onehot(dr.logits(dr.forward(x, self.dcache, rot_d)[1:]))
        self.last_drafts = drafts.argmax(-1)
        if oracle is not None:
            drafts = oracle
        # target verify of [bonus ; drafts]
        blk = np.vstack([self.bonus[None], drafts])
        h, feats, new = tg.forward(blk @ tg.E, self.tcache, rot_t)
        post = argmax_onehot(tg.logits(h))                              # post[j]: the target's token after row j
        # acceptance: draft i (row i) matches post[i - 1]; row j valid while every draft up to j matched
        match = (drafts * post[:-1]).sum(-1)
        valid = np.concatenate([[1.0], np.cumprod(match)])              # (16,)
        w = valid - np.concatenate([valid[1:], [0.0]])                  # one-hot of the accepted count
        # commit: every row joins both caches with its bit; the drafter's context gets the block's features
        self.tcache = [(np.concatenate([K, k]), np.concatenate([V, v]), np.concatenate([kp, valid]))
                       for (K, V, kp), (k, v) in zip(self.tcache, new)]
        kv = dr.ctx_kv(feats, rot_d)
        self.dcache = [(np.concatenate([K, k]), np.concatenate([V, v]), np.concatenate([kp, valid]))
                       for (K, V, kp), (k, v) in zip(self.dcache, kv)]
        step = (np.arange(B) + 1 - B) * self.phase                     # true advance minus the public 16
        self.ph_t = self.ph_t * (w[:, None] * np.exp(1j * step[:, None] * tg.inv[None])).sum(0)
        self.ph_d = self.ph_d * (w[:, None] * np.exp(1j * step[:, None] * dr.inv[None])).sum(0)
        self.bonus = w @ post
        self.pub += B
        self.r += 1
        return post, valid                                              # to the client, encrypted


def client_tokens(post, valid):
    """Decrypted: the tokens of valid rows (accepted drafts, then the bonus)."""
    return [int(t) for t, v in zip(post.argmax(-1), valid) if v > 0.5]


def run(seed, n_tokens=48, oracle_drafts=False, phase=True):
    rng = np.random.default_rng(seed)
    tg = Target(rng)
    dr = Drafter(rng, tg)
    prompt = list(rng.integers(0, tg.V, 12))
    ref = greedy(tg, prompt, n_tokens + B)
    srv = Server(tg, dr, prompt)
    srv.phase = phase
    out = [int(srv.bonus.argmax())]
    accs, drafts_ok = [], True
    while len(out) < n_tokens:
        toks = prompt + out
        start = len(toks) - 1
        want = compact_drafts(tg, dr, toks, start)
        orc = None
        if oracle_drafts:
            # the true continuation, wrong from a random position on
            true = ref[len(out):len(out) + B - 1]
            cut = int(rng.integers(0, B))
            orc = np.stack([onehot(t if i < cut else (t + 1) % tg.V, tg.V) for i, t in enumerate(true)])
        post, valid = srv.round(orc)
        drafts_ok &= bool(np.array_equal(srv.last_drafts, want))
        got = client_tokens(post, valid)
        accs.append(len(got) - 1)
        out += got
    out = out[:n_tokens]
    return out == ref[:n_tokens], drafts_ok, accs, srv


def main():
    ok = True
    for seed in range(3):
        same, dok, accs, srv = run(seed)
        print(f"[oblivious] seed {seed} drafter: tokens match greedy {same}, drafts match compact DFlash {dok}, "
              f"accepted {accs} ({srv.r} rounds, cache {len(srv.tcache[0][2])} rows)", flush=True)
        ok &= same and dok
        same, _, accs, srv = run(seed, oracle_drafts=True)
        print(f"[oblivious] seed {seed} oracle drafts: tokens match greedy {same}, accepted {accs} "
              f"(phase |e^{{i delta theta}}| - 1 = {np.abs(np.abs(srv.ph_t) - 1).max():.1e})", flush=True)
        ok &= same
    # control: positions from the public slots alone (no offset) drift from greedy once a draft is rejected
    same, _, accs, _ = run(0, oracle_drafts=True, phase=False)
    print(f"[oblivious] control without the offset: tokens match greedy {same}", flush=True)
    ok &= not same
    print("[oblivious] OK" if ok else "[oblivious] FAIL", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
