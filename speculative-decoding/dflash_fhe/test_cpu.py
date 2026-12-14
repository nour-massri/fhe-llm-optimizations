"""CPU tests for lane-packed DFlash geometry and per-head RMSNorm (no perseus._pc)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dflash_fhe.block import (  # noqa: E402
    DraftLayerWeights,
    DraftWeights,
    draft_forward,
    fuse_context,
    packing_plan,
)
from dflash_fhe.draft_block import (  # noqa: E402
    block_positions,
    block_token_ids,
    drafter_positions,
    full_block_rate,
    greedy_accept,
    mask_block_slots,
    token0_slots,
    tokens_per_round,
)
from dflash_fhe.geometry import (  # noqa: E402
    DFLASH_LLAMA_TRAIN_BLOCK,
    DraftGeom,
    choose_block,
    dflash_llama31_drafter,
    gamma_interleaved,
    llama31_8b,
    max_block_one_ct,
    pack_cost,
    pack_rows,
    perseus_sites,
    round_units,
    unpack_rows,
)
from dflash_fhe.per_head_norm import (  # noqa: E402
    rms_norm_per_head_numpy,
    rms_norm_per_head_slots,
)


def test_llama31_block10_fits_one_complex_ciphertext():
    g = llama31_8b(10)
    cost = pack_cost(g)
    assert g.t == 8
    assert cost["chunks"] == 2
    assert cost["packed_ciphertexts"] == 1
    assert cost["decode_streams"] == 10
    assert cost["nonlinear_share"] == 10.0
    assert cost["fits_one_complex_ct"]
    assert packing_plan(g)["avoid"] == "block_size independent decode streams"


def test_pack_unpack_roundtrip():
    g = DraftGeom(N=1024, hid=128, dim=128, H=4, H_real=4, E=256, E_real=256, block_size=10)
    assert g.t == 8 and g.n_ciphertexts == 1
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((10, 128))
    got = unpack_rows(pack_rows(rows, g), g)
    np.testing.assert_allclose(got, rows, atol=1e-12)


@pytest.mark.parametrize("block_size,t,expect_ct", [(8, 8, 1), (9, 8, 1), (16, 8, 1), (17, 8, 2)])
def test_ciphertext_count(block_size, t, expect_ct):
    hid = 128
    N = hid * t
    g = DraftGeom(N=N, hid=hid, dim=hid, H=4, H_real=4, E=256, E_real=256, block_size=block_size)
    assert pack_cost(g)["packed_ciphertexts"] == expect_ct


def test_per_head_norm_matches_manual():
    g = DraftGeom(N=1024, hid=128, dim=128, H=4, H_real=4, E=256, E_real=256, block_size=5)
    rng = np.random.default_rng(1)
    x = rng.standard_normal((5, 128))
    gamma = 0.7 + 0.3 * rng.standard_normal(g.d_head_real)
    got = rms_norm_per_head_numpy(x, g, eps=1e-6, gamma=gamma, inv_out_scale=0.5)
    want = np.zeros_like(x)
    gvec = gamma_interleaved(gamma, g)
    for h in range(4):
        cols = [j * 4 + h for j in range(32)]
        block = x[:, cols]
        ms = (block * block).mean(axis=-1, keepdims=True)
        want[:, cols] = 0.5 * block / np.sqrt(ms + 1e-6) * gvec[cols]
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


def test_per_head_norm_slots_matches_rows():
    g = DraftGeom(N=1024, hid=128, dim=128, H=4, H_real=4, E=256, E_real=256, block_size=3)
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((3, 128))
    gamma = rng.standard_normal(g.d_head_real)
    # One real chunk holds up to t=8 tokens; pack first 3 on lanes 0..2.
    slots = np.zeros(g.N)
    for lane, row in enumerate(rows):
        slots[np.arange(g.dim) * g.t + lane] = row
    got_slots = rms_norm_per_head_slots(slots, g, lanes=[0, 1, 2], eps=1e-6, gamma=gamma)
    got_rows = np.stack([got_slots[np.arange(g.dim) * g.t + lane] for lane in range(3)])
    want = rms_norm_per_head_numpy(rows, g, eps=1e-6, gamma=gamma)
    np.testing.assert_allclose(got_rows, want, rtol=1e-10, atol=1e-10)


def test_th_ladder_isolates_heads():
    """A rotate-sum with stride tH must not mix different heads."""
    g = DraftGeom(N=1024, hid=128, dim=128, H=4, H_real=4, E=256, E_real=256, block_size=1)
    slots = np.zeros(g.N)
    # Put energy only on head 1.
    for j in range(g.d_head_real):
        slots[g.slot(j, 1, 0)] = float(j + 1)
    from dflash_fhe.per_head_norm import _rotate_and_sum

    S = _rotate_and_sum(slots * slots, g.tH, g.N)
    s1 = sum((j + 1) ** 2 for j in range(g.d_head_real))
    assert math.isclose(S[g.slot(0, 1, 0)], s1, rel_tol=0, abs_tol=1e-9)
    assert math.isclose(S[g.slot(0, 0, 0)], 0.0, abs_tol=1e-12)
    assert math.isclose(S[g.slot(0, 2, 0)], 0.0, abs_tol=1e-12)


def _toy_weights(g: DraftGeom, n_ctx_layers: int = 2, n_layers: int = 1, H_kv: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    dim, H, dh = g.dim, g.H_real, g.d_head_real
    E = 4 * dim

    def layer():
        return DraftLayerWeights(
            Wq=rng.normal(scale=0.02, size=(H * dh, dim)),
            Wk=rng.normal(scale=0.02, size=(H_kv * dh, dim)),
            Wv=rng.normal(scale=0.02, size=(H_kv * dh, dim)),
            Wo=rng.normal(scale=0.02, size=(dim, H * dh)),
            Wgate=rng.normal(scale=0.02, size=(E, dim)),
            Wup=rng.normal(scale=0.02, size=(E, dim)),
            Wdown=rng.normal(scale=0.02, size=(dim, E)),
            ln1=np.ones(dim),
            ln2=np.ones(dim),
            q_norm=np.ones(dh),
            k_norm=np.ones(dh),
            eps=1e-6,
        )

    return DraftWeights(
        fc=rng.normal(scale=0.02, size=(n_ctx_layers * dim, dim)),
        hidden_norm=np.ones(dim),
        layers=[layer() for _ in range(n_layers)],
        final_norm=np.ones(dim),
        eps=1e-6,
    )


def test_draft_forward_shapes_and_finite():
    g = DraftGeom(N=512, hid=64, dim=64, H=4, H_real=4, E=128, E_real=128, block_size=4, head_real=16)
    assert g.d_head_real == 16
    w = _toy_weights(g, n_ctx_layers=2, n_layers=2, H_kv=2, seed=3)
    rng = np.random.default_rng(4)
    noise = rng.standard_normal((g.block_size, g.dim))
    ctx = rng.standard_normal((5, 2, g.dim))
    T = 5 + g.block_size
    pos = np.arange(T)[:, None]
    inv = 1.0 / (10000.0 ** (np.arange(0, g.d_head_real, 2) / g.d_head_real))
    ang = pos * inv
    cos = np.concatenate([np.cos(ang), np.cos(ang)], axis=-1)
    sin = np.concatenate([np.sin(ang), np.sin(ang)], axis=-1)
    fused = fuse_context(ctx, w)
    assert fused.shape == (5, g.dim)
    out = draft_forward(noise, ctx, w, g, cos, sin)
    assert out.shape == (g.block_size, g.dim)
    assert np.isfinite(out).all()


def test_streams_vs_packed_cost_monotonic():
    """Larger blocks that still fit one complex CT keep the same packed bill."""
    a, b = pack_cost(llama31_8b(8)), pack_cost(llama31_8b(10))
    assert a["packed_ciphertexts"] == b["packed_ciphertexts"] == 1
    assert b["nonlinear_share"] > a["nonlinear_share"]


def test_block16_is_default_and_fills_one_complex_ciphertext():
    g = dflash_llama31_drafter()
    cost = pack_cost(g)
    assert g.block_size == max_block_one_ct(g.t) == 16
    assert llama31_8b().block_size == 16
    assert g.E_real == 12288 and g.tp_E == 2
    assert cost["drafts"] == 15
    assert cost["packed_ciphertexts"] == 1
    assert cost["idle_lanes"] == 0 and cost["idle_lanes_last_chunk"] == 0
    assert cost["nonlinear_share"] == 16.0
    assert DFLASH_LLAMA_TRAIN_BLOCK == 10


def test_perseus_sites_flat_from_9_to_16():
    """Perseus pairs real lane l with imaginary lane l; attention runs per query chunk."""
    sites = {b: perseus_sites(dflash_llama31_drafter(b)) for b in (4, 8, 10, 12, 16, 17, 24, 32)}
    flat = {"hidden_cts": 1, "linear_pairs": 8, "mlp_cts": 4, "query_chunks": 2}
    for b in (10, 12, 16):
        assert sites[b] == flat
    assert sites[8] == dict(flat, query_chunks=1)
    assert sites[4] == {"hidden_cts": 1, "linear_pairs": 4, "mlp_cts": 2, "query_chunks": 1}
    assert sites[17] == {"hidden_cts": 2, "linear_pairs": 9, "mlp_cts": 5, "query_chunks": 3}
    assert sites[32] == {"hidden_cts": 2, "linear_pairs": 16, "mlp_cts": 8, "query_chunks": 4}
    assert round_units(dflash_llama31_drafter(10)) == round_units(dflash_llama31_drafter(16))
    assert round_units(dflash_llama31_drafter(17)) > round_units(dflash_llama31_drafter(16))


def test_n_pairs_matches_perseus_chunks_definition():
    for t in (2, 4, 8):
        for b in range(1, 4 * t + 1):
            g = DraftGeom(N=64 * t, hid=64, dim=64, H=4, H_real=4, E=128, E_real=128, block_size=b)
            n_chunks = -(-b // t)
            n_ct = (n_chunks + 1) // 2
            lanes = lambda k: list(range(k * t, min(b, (k + 1) * t)))  # noqa: E731
            assert g.n_pairs == sum(len(lanes(2 * c)) for c in range(n_ct))


def test_choose_block_prefers_tau_inside_flat_region():
    assert choose_block({8: 4.1, 10: 4.3, 16: 4.6}) == 16
    assert choose_block({10: 4.3, 16: 4.2}) == 10
    # b=8 skips the second query chunk, so it wins when τ is flat.
    assert choose_block({8: 4.2, 16: 4.25}) == 8
    # 17 crosses into a second ciphertext: needs a large τ gain to pay for it.
    assert choose_block({16: 4.6, 17: 4.8}) == 16
    assert choose_block({16: 4.6, 17: 9.0}) == 17


def test_block16_construction_and_positions():
    ids = block_token_ids(last_token=42, mask_token_id=128002, block_size=16)
    assert ids.tolist() == [42] + [128002] * 15
    np.testing.assert_array_equal(block_positions(100, 16), np.arange(100, 116))
    np.testing.assert_array_equal(drafter_positions(100, 3, 16), np.arange(97, 116))
    with pytest.raises(ValueError):
        drafter_positions(2, 3, 16)


def test_encrypted_token_plus_plaintext_mask_equals_packed_block():
    """Client encrypts token 0 alone; adding the public mask block gives the packed block."""
    g = DraftGeom(N=1024, hid=128, dim=128, H=4, H_real=4, E=256, E_real=256, block_size=16)
    assert g.t == 8 and g.n_ciphertexts == 1
    rng = np.random.default_rng(5)
    last, mask = rng.standard_normal(128), rng.standard_normal(128)
    rows = np.vstack([last[None], np.repeat(mask[None], 15, axis=0)])
    (want,) = pack_rows(rows, g)
    (mask_pt,) = mask_block_slots(mask, g)
    np.testing.assert_allclose(token0_slots(last, g) + mask_pt, want, atol=1e-12)
    np.testing.assert_allclose(unpack_rows([want], g), rows, atol=1e-12)


@pytest.mark.parametrize(
    "drafts,posterior,expect",
    [
        ([5, 6, 7, 8], [5, 6, 7, 8, 9], (4, 9, 5)),
        ([5, 6, 0, 8], [5, 6, 7, 8, 9], (2, 7, 3)),
        ([0, 6, 7, 8], [5, 6, 7, 8, 9], (0, 5, 1)),
    ],
)
def test_greedy_accept_matches_dflash(drafts, posterior, expect):
    block = [1] + drafts
    assert greedy_accept(block, posterior) == expect


def test_block_sweep_summary_on_fake_runs():
    from dflash_fhe.block_sweep import summarize, table

    runs = [
        {"acc": {10: [10, 4, 2], 16: [16, 4, 2]}, "ids": {10: [1, 2, 3], 16: [1, 2, 3]}},
        {"acc": {10: [3, 3], 16: [3, 5]}, "ids": {10: [4, 5], 16: [4, 6]}},
    ]
    s10, s16 = summarize(runs, 10, 10), summarize(runs, 16, 10)
    assert s10["tokens_per_round"] == pytest.approx((16 / 3 + 3) / 2)
    assert s16["tokens_per_round"] == pytest.approx((22 / 3 + 4) / 2)
    assert s10["full_block_rate"] == pytest.approx(1 / 5) and s16["full_block_rate"] == pytest.approx(1 / 5)
    assert s10["same_output"] == 1.0 and s16["same_output"] == 0.5
    assert sum(s16["histogram"]) == pytest.approx(1.0) and len(s16["histogram"]) == 17
    best = choose_block({10: s10["tokens_per_round"], 16: s16["tokens_per_round"]})
    assert best == 16
    assert "| 16 * |" in table("fake", [s10, s16], best)


def test_diverge_probe_helpers():
    from dflash_fhe.diverge_probe import bitwise_classes, first_diff, summarize_trace

    assert first_diff([1, 2, 3], [1, 2, 3]) is None
    assert first_diff([1, 2, 3], [1, 5, 3]) == 1
    assert first_diff([1, 2], [1, 2, 3]) == 2
    rows = {1: np.array([1.0, 2.0]), 2: np.array([1.0, 2.0]), 3: np.array([1.0, 2.5]), 4: np.array([1.0, 2.0])}
    assert bitwise_classes(rows, np.array_equal) == [[1, 2, 4], [3]]
    records = [
        {"div": {16: {"at": None}}},
        {"div": {16: {"at": 40, "gap": 0.125, "block_tok": 7, "top2": [5, 7]}}},
        {"div": {16: {"at": 100, "gap": -0.5, "block_tok": 9, "top2": [9, 3]}}},
        {"div": {16: {"at": 12}}},
    ]
    s = summarize_trace(records, 16, 0.25)
    assert s["same_as_greedy"] == 0.25 and s["diverged"] == 3
    assert s["median_first_diff"] == 40 and s["max_abs_gap"] == 0.5
    assert s["frac_gap_below_0.25"] == 0.5 and s["block_token_in_top2"] == 1.0


def test_greedy_accept_block16_full():
    rng = np.random.default_rng(6)
    posterior = rng.integers(0, 1000, size=16)
    block = np.concatenate([[7], posterior[:-1]])
    accepted, bonus, produced = greedy_accept(block, posterior)
    assert (accepted, produced) == (15, 16) and bonus == posterior[15]
    assert full_block_rate([16, 3, 16, 1], 16) == 0.5
    assert tokens_per_round([16, 3, 16, 1]) == 9.0


# ── the Perseus drafter layer's float64 reference and the bootstrap counter (numpy only) ──

@pytest.fixture
def small_layer(monkeypatch):
    """perseus_layer at H=4, H_KV=2, DH=8 (hid 32) with random weights, plus block.py's weights for the same layer."""
    from dflash_fhe import perseus_layer as PL
    for k, v in {"H": 4, "H_KV": 2, "DH": 8, "HID": 32}.items():
        monkeypatch.setattr(PL, k, v)
    rng = np.random.default_rng(7)
    hid, kv, E = 32, 16, 48
    m = {"q": rng.standard_normal((hid, hid)) / 6, "k": rng.standard_normal((kv, hid)) / 6,
         "v": rng.standard_normal((kv, hid)) / 6, "o": rng.standard_normal((hid, hid)) / 6,
         "qn": 1 + 0.1 * rng.standard_normal(8), "kn": 1 + 0.1 * rng.standard_normal(8),
         "ln1": 1 + 0.1 * rng.standard_normal(hid), "ln2": 1 + 0.1 * rng.standard_normal(hid),
         "gate": rng.standard_normal((E, hid)) / 6, "up": rng.standard_normal((E, hid)) / 6,
         "down": rng.standard_normal((hid, E)) / 7}
    lw = DraftLayerWeights(Wq=m["q"], Wk=m["k"], Wv=m["v"], Wo=m["o"], Wgate=m["gate"], Wup=m["up"],
                           Wdown=m["down"], ln1=m["ln1"], ln2=m["ln2"], q_norm=m["qn"], k_norm=m["kn"])
    return PL, m, lw, rng


def test_perseus_layer_ref_matches_block_reference(small_layer):
    from dflash_fhe.block import draft_layer
    PL, m, lw, rng = small_layer
    b, C = 5, 11
    x, fused = rng.standard_normal((b, 32)), rng.standard_normal((C, 32))
    inv = 1.0 / (1e6 ** (np.arange(0, 8, 2) / 8))
    r = PL.layer_ref(x, fused, m, None, inv, mirror=False)
    ang = np.arange(C + b)[:, None] * inv[None, :]
    cos, sin = np.cos(np.concatenate([ang, ang], 1)), np.sin(np.concatenate([ang, ang], 1))
    g = DraftGeom(N=256, hid=32, dim=32, H=4, H_real=4, E=48, E_real=48, block_size=b)
    np.testing.assert_allclose(r["out"], draft_layer(x, fused, lw, g, cos, sin), rtol=1e-10, atol=1e-12)
    assert r["k_c"].shape == (C - 1, 16) and r["kn_d"].shape == (b, 16)


def test_perseus_layer_rope_and_layouts(small_layer):
    PL, _m, _lw, rng = small_layer
    a = rng.standard_normal((3, 2, 8))
    inv = 1.0 / (1e6 ** (np.arange(0, 8, 2) / 8))
    np.testing.assert_allclose(PL._rope(a, [0, 0, 0], inv), a)
    # rotate-half RoPE = complex rotation of (x_j, x_{j + DH/2}) by pos * inv_j
    got = PL._rope(a, [5, 5, 5], inv)
    z = (a[..., :4] + 1j * a[..., 4:]) * np.exp(1j * 5 * inv)
    np.testing.assert_allclose(got, np.concatenate([z.real, z.imag], -1), atol=1e-12)
    W = np.arange(3 * 16, dtype=float).reshape(3, 16)
    e = PL.expand_kv(W)                          # query head h reads KV head h // 2
    np.testing.assert_array_equal(e[:, 8:16], W[:, 0:8])
    np.testing.assert_array_equal(e[:, 16:24], W[:, 8:16])
    rows = np.arange(32, dtype=float)[None]
    assert PL.inter(rows)[0, 1 * 4 + 2] == 2 * 8 + 1     # column j H + h <- h DH + j


def test_twin_context_rows_tiles_after_bos():
    from dflash_fhe.twin import context_rows
    f = np.arange(5, dtype=float)[:, None] * np.ones((1, 3))
    np.testing.assert_array_equal(context_rows(f, 3)[:, 0], [0, 1, 2])
    np.testing.assert_array_equal(context_rows(f, 11)[:, 0], [0, 1, 2, 3, 4, 1, 2, 3, 4, 1, 2])


def test_count_bts_graph_and_plan(tmp_path):
    import json
    from dflash_fhe.count_bts import graph_counts, plan_counts, step_of
    assert step_of("sc_blk3_attn_softmax_12") == "attn.softmax"
    assert step_of("sc_blk0_ctx_qkv_4") == "ctx.qkv"
    assert step_of("sc_blk1_ln~2_7") == "ln"
    assert step_of("ct_5") == "?"
    nodes = [{"op_type": "auto_bootstrap", "output": "sc_blk0_ln_1", "args": {"route": {"slots": 0}}},
             {"op_type": "auto_bootstrap", "output": "sc_blk0_attn_softmax_2", "args": {"route": {"slots": 256}}},
             {"op_type": "deliberate_bootstrap", "output": "sc_blk0_attn_softmax_3", "args": {"route": {"slots": 1}}},
             {"op_type": "hint", "inputs": ["sc_blk0_mlp_4"], "args": {"fired": True}},
             {"op_type": "hint", "inputs": ["sc_blk0_mlp_5"], "args": {"fired": False}},
             {"op_type": "mult", "output": "sc_blk0_mlp_6"}]
    p = tmp_path / "graph.json"
    p.write_text(json.dumps({"nodes": nodes}))
    g, delib = graph_counts(str(p))
    assert g["total"] == 4 and g["slots"] == {"dense": 2, "s256": 1, "s1": 1}
    assert g["kind"] == {"auto_bootstrap": 2, "deliberate_bootstrap": 1, "hint": 1}
    assert delib == {"sc_blk0_attn_softmax_3": 1}
    plan = {"summary": {"total_bootstraps": 4, "num_placements": 2, "num_hint_bootstraps": 1,
                        "num_deliberate_bootstrap_nodes": 1, "exit_level": 20},
            "placements": [{"target_var": "sc_blk0_ln_1"}, {"target_var": "sc_blk0_mlp_6"}],
            "hint_fire": ["sc_blk0_mlp_4"], "sparse_slots": {"sc_blk0_mlp_6": 256}}
    q = tmp_path / "block_0_placement.json"
    q.write_text(json.dumps(plan))
    pc = plan_counts(str(q), delib)
    assert pc["total"] == pc["listed"] == 4 and pc["slots"] == {"dense": 2, "s256": 1, "s1": 1}
