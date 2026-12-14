"""The encrypted DFlash drafter on Perseus's CPU twin (fakecap): every layer's taps against float64 exact and mirror
references, the 5-layer drafts against the plaintext drafts, and each layer's graph for the bootstrap planner.

    python speculative-decoding/dflash_fhe/twin.py --acts acts_c129.npz --configs configs_llama.json \
        --snapshot <drafter snapshot> --b 16 --layers 5 --capture graphs/dflash_b16 --out twin_b16.json

Each layer is one captured stage (block_<layer>/graph.json). The context: its K/V recomputed from the fused rows
in every layer (`--kv recompute`), or read from a K/V cache (`--kv cached`: fresh ciphertexts of the twin's own
context K/V, computed outside the captured stage). `--all-queries` runs dflash.py's zero queries on every context
chunk instead of the draft-only softmax. Needs the patched perseus/impl/prefill.py (prefill_attention's q0).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# make_plan.sh's decode runtime line at tH = 256: the planner's contract, so the capture runs under it
DFLASH_RUNTIME = (
    "FIDESLIB_BTS_SHIFT=1 FIDESLIB_SPRU=64 FIDESLIB_BTS_RAISE_DROPS=1,3,5 SM_DEN_RECIP=1 FIDESLIB_BTS_REAL=1 "
    "GELU_FOLD=1 LN_CHEB=1 SM_GS_FIRST=1 SM_PERIODIC=2 SM_FOLD=1 FIDESLIB_BTS_SPARSE_B=1 FIDESLIB_ROT_KEY_BAND=32 "
    "KV_LANES=1 CHEB_BSGS=1 QKV_LANES=1 BTS_MAX_INPUT_LEVEL=50 IMPL_SCOPED_NAMES=1 SPARSE_BTS_SLOTS=256,1 "
    "FIDESLIB_BTS_SPARSE_B_MAX=1024 SPARSE_LEVEL_BUDGET=3,3 SM_HRS_PACK=1 CUTMAX_PAIR=1 IMPL_DEAD_OPS=1 "
    "LADDER_RADIX_BITS=3 FIDESLIB_DISCARD_SCRATCH=0")


def runtime_env():
    return dict(kv.split("=", 1) for kv in DFLASH_RUNTIME.split())


def open_twin(capture=None):
    """(model, rt, inf): a fakecap session on the n32 chain at the drafter's dims, under DFLASH_RUNTIME."""
    import perseus_layer as PL
    d = PL.dims()
    from perseus.examples.llama import env
    over = {"FIDESLIB_ENCODE_NOSYNC": "0", **runtime_env(), "LLAMA_PACKING": "cachemir_complex"}
    for k, v in env.dims_env(d).items():
        over.setdefault(k, v)
    env.export_env(None, chain="n32", **{"CKKS_COMPLEX": "1", **over})
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if capture:
        os.environ["FHE_GRAPH_DIR"] = capture
        os.environ.setdefault("FHE_GRAPH_CAPTURE_TOKEN", "1")
    from perseus.impl import fakecap
    from perseus.impl.driver import ImplModel
    from perseus.impl.layout import ladder_radix_bits, ladder_radix_steps
    from perseus.impl.prefill import prefill_rot_steps
    rot = prefill_rot_steps(d) | ladder_radix_steps(d, ladder_radix_bits())
    fakecap.session_env(env.ENV, {"CKKS_COMPLEX": "1", **over})
    _, inf = fakecap.make_session(d, set(env.rot_steps(d)) | rot)
    model = ImplModel(inf, core=fakecap.core, dims=d)
    if capture:
        model.set_capture(capture)
        from perseus.impl.magtape import save_rot_steps
        save_rot_steps(capture, inf.fhe.loaded_rot_steps)
    return model, model.rt, inf


def context_rows(fused, C):
    """Context rows 0..C-1: the captured ones, tiled past them (a structure-only length)."""
    if C <= fused.shape[0]:
        return fused[:C]
    reps = -(-(C - 1) // (fused.shape[0] - 1))
    body = np.concatenate([fused[1:]] * reps)[:C - 1]
    return np.concatenate([fused[:1], body])


def lm_head(target_snapshot):
    import torch
    from safetensors import safe_open
    idx = json.load(open(os.path.join(target_snapshot, "model.safetensors.index.json")))["weight_map"]
    with safe_open(os.path.join(target_snapshot, idx["lm_head.weight"]), framework="pt") as f:
        return f.get_tensor("lm_head.weight").float()


def argmax_rows(n, W):
    import torch
    return (torch.from_numpy(n[1:].astype(np.float32)) @ W.T).argmax(-1).numpy()


def drafts(x, norm_w, W, eps=1e-6):
    """argmax of lm_head(norm(x)) on the draft positions 1..b-1."""
    return argmax_rows(x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * norm_w, W)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", required=True)
    ap.add_argument("--configs", required=True)
    ap.add_argument("--snapshot", required=True, help="drafter snapshot dir")
    ap.add_argument("--target-snapshot", default=None, help="Llama snapshot (lm_head) for the draft check")
    ap.add_argument("--b", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=None, help="context length C (default: the capture's)")
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--kv", choices=("recompute", "cached"), default="recompute")
    ap.add_argument("--all-queries", action="store_true", help="dflash.py's zero queries on every context chunk")
    ap.add_argument("--capture", default=None)
    ap.add_argument("--no-taps", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t_all = time.time()
    model, rt, inf = open_twin(a.capture)
    import perseus_layer as PL
    from perseus.impl.attention import Rope
    from perseus.impl.prefill import Chunks, encode_prompt
    d = rt.dims
    ops = rt.ops
    z = np.load(a.acts)
    C = a.ctx or int(z["ctx"])
    fused = context_rows(z["fused"].astype(np.float64), C)
    x0 = z[f"x_b{a.b}"].astype(np.float64)
    hf_h = z[f"h_b{a.b}"].astype(np.float64)
    b = x0.shape[0]
    cfgs = PL.load_cfgs(a.configs)
    dr = PL.Drafter(a.snapshot)
    rope = Rope(cfgs.inv_freq)
    ch_c = Chunks(C - 1, d.t, base=1)
    ch_d = Chunks(b, d.t, base=C)
    taps_on = not a.no_taps
    print(f"[twin] C={C} b={b} layers={a.layers} kv={a.kv} queries={'all' if a.all_queries else 'draft'} "
          f"capture={a.capture} ({time.time() - t_all:.0f}s)", flush=True)
    model.token_begin(0)
    X = encode_prompt(rt, x0, ch_d)
    x_ex, x_mi = x0.copy(), x0.copy()
    report = {"C": C, "b": b, "kv": a.kv, "all_queries": a.all_queries, "layers": []}
    for li in range(a.layers):
        t0 = time.time()
        m = dr.layer(li)
        cfg = cfgs.layers[li]
        w = PL.encode_layer(m, cfg, d)
        prefix = PL.bos_prefix(m, fused[0], d)
        t_enc = time.time() - t0
        x_in = PL.decode_hid(rt, X, ch_d) if taps_on else None
        live = Chunks(1, d.t, base=C) if li == 0 and np.all((x0[1:] ** 2).mean(-1) <= 1e-12) else ch_d
        got = {}

        def tap(name, cts, ch, got=got):
            if taps_on:
                got[name] = (cts, ch)
        ctx_kv = None
        if a.kv == "cached":       # the cache's ciphertexts: the twin's own context K/V, re-encrypted fresh
            Kc, Vc = PL.context_kv(rt, encode_prompt(rt, fused[1:], ch_c), w, cfg, ch_c, tap)
            zero = np.zeros(d.dim)
            fresh = lambda cts: [ops.add_pt(model.core.encode_token_input(inf, zero), ops.decrypt_slots_complex(c))
                                 for c in cts]
            ctx_kv = (fresh(Kc), fresh(Vc))
        bts0 = int(inf.fhe.total_bootstraps)
        cap = model.enter_stage(li, 1)
        ins = list(X)
        ctx = encode_prompt(rt, fused[1:], ch_c) if ctx_kv is None else None
        for i, ct in enumerate(ins):
            inf.name_ct(ct, f"pf_x{i}")
        for i, ct in enumerate(ctx or []):
            inf.name_ct(ct, f"pf_ctx{i}")
        if ctx_kv is not None:
            for i, (k_, v_) in enumerate(zip(*ctx_kv)):
                inf.name_ct(k_, f"pf_kc{i}"); inf.name_ct(v_, f"pf_vc{i}")
        with rt.step(f"blk{li}"):
            X = PL.dflash_layer(rt, X, w, cfg, ch_d, ch_c, rope, prefix, ctx=ctx, ctx_kv=ctx_kv, live=live,
                                draft_only=not a.all_queries, tap=tap)
        model.exit_stage(li, cap)
        from perseus.impl.prefill import evict_block_masks
        evict_block_masks(rt)
        nb = int(inf.fhe.total_bootstraps) - bts0
        rec = {"layer": li, "eager_bootstraps": nb, "seconds": round(time.time() - t0, 1),
               "encode_s": round(t_enc, 1)}
        if taps_on:
            ref_e = PL.layer_ref(x_in, fused, m, cfg, cfgs.inv_freq, mirror=False)
            ref_m = PL.layer_ref(x_in, fused, m, cfg, cfgs.inv_freq, mirror=True)
            sc = PL.tap_scales(cfg)
            steps = {}
            for name, (cts, ch) in got.items():
                lay, s, tf = sc[name]
                tw = (PL.decode_hid(rt, cts, ch) if lay == "hid" else PL.decode_E(rt, cts, ch)) / s
                e, mi = tf(ref_e[name]), tf(ref_m[name])
                ratio = float(np.vdot(tw, mi) / max(np.vdot(mi, mi), 1e-300))
                steps[name] = {"twin_vs_mirror": PL.rel(tw, mi), "twin_vs_exact": PL.rel(tw, e),
                               "mirror_vs_exact": PL.rel(mi, e), "lsq_ratio": ratio,
                               "absmax": float(np.abs(e).max())}
            rec["steps"] = steps
            x_out = PL.decode_hid(rt, X, ch_d)
            x_ex = PL.layer_ref(x_ex, fused, m, cfg, cfgs.inv_freq, mirror=False)["out"]
            x_mi = PL.layer_ref(x_mi, fused, m, cfg, cfgs.inv_freq, mirror=True)["out"]
            rec["chain"] = {"twin_vs_mirror": PL.rel(x_out, x_mi), "twin_vs_exact": PL.rel(x_out, x_ex),
                            "mirror_vs_exact": PL.rel(x_mi, x_ex)}
            if C == int(z["ctx"]):
                rec["chain"]["exact_vs_hf"] = PL.rel(x_ex, hf_h[li])
            line = " ".join(f"{k}={v['twin_vs_mirror']:.2e}" for k, v in steps.items())
            print(f"[twin] layer {li}: bts={nb} {rec['seconds']}s chain {rec['chain']}\n        twin/mirror {line}",
                  flush=True)
        else:
            print(f"[twin] layer {li}: bts={nb} {rec['seconds']}s", flush=True)
        report["layers"].append(rec)
        del w
    if taps_on and a.layers == len(cfgs.layers) and a.target_snapshot and C == int(z["ctx"]):
        W = lm_head(a.target_snapshot)
        nw = dr.t("norm.weight")
        x_out = PL.decode_hid(rt, X, ch_d)
        dt = {"twin": drafts(x_out, nw, W), "mirror": drafts(x_mi, nw, W), "exact": drafts(x_ex, nw, W),
              "hf_fp32": argmax_rows(z[f"final_b{a.b}"].astype(np.float64), W)}
        hf = z[f"draft_b{a.b}"]
        report["drafts"] = {k: v.tolist() for k, v in dt.items()} | {"hf_bf16_capture": hf.tolist()}
        report["draft_agree"] = {k: int((v == dt["exact"]).sum()) for k, v in dt.items()}
        print(f"[twin] drafts {report['drafts']}\n       agree with exact (of {b - 1}): {report['draft_agree']}",
              flush=True)
    report["total_s"] = round(time.time() - t_all, 1)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(report, f, indent=1)
    print(f"[twin] done {report['total_s']}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
