# DFlash drafter under FHE: lane packing

## Why lane packing matters

CKKS ciphertexts for Llama-3.1-8B use `N = 32768` slots. Cachemir lays out one
hidden vector of width `hid = 4096` with stride `t = N / hid = 8`:

| layout | what fills the 8 lanes | nonlinear bill |
| --- | --- | --- |
| decode (CacheMir / Perseus) | 1 live token (+ replicas) | 1× Softmax/SiLU/RMSNorm/bootstrap **per token** |
| prefill chunk | up to 8 distinct tokens | 1× shared across those tokens |
| **DFlash draft block (this path)** | the `block_size` draft positions | 1× shared across the block |

Speculative decoding only wins under FHE if the **extra** draft tokens ride in
lanes that single-token decode was already paying for. Taurus (ICLR 2027
submission) measured the same effect on the target forward: packing 16
candidates costs about one decode step, not sixteen. The same slot math applies
to the drafter.

The FHE block is **16** (the committed token + 15 drafts) on Llama-3.1-8B:

- `ceil(16 / 8) = 2` chunks → **1 complex ciphertext** (real + imag), no idle lanes
- independent decode streams would pay **16×** the nonlinear work
- lane packing pays **1×** (`nonlinear_share = 16`)

```python
from dflash_fhe import dflash_llama31_drafter, pack_cost
print(pack_cost(dflash_llama31_drafter()))
# block_size=16, drafts=15, packed_ciphertexts=1, idle_lanes=0, nonlinear_share=16.0
```

## Why 16 and not the checkpoint's 10

`perseus_sites` counts what Perseus's prefill path pays per layer. Perseus runs
one linear per (real lane, imaginary lane) pair and splits the ciphertext back
into real chunks for attention:

| block | hidden cts | linear pairs | MLP cts | Softmax query chunks | idle lanes |
| --- | --- | --- | --- | --- | --- |
| 8 | 1 | 8 | 4 | 1 | 8 |
| 10 (trained) | 1 | 8 | 4 | 2 | 6 |
| 16 | 1 | 8 | 4 | 2 | 0 |
| 17 | 2 | 9 | 5 | 3 | 15 |

Blocks 9–16 cost the same, so a block of 10 leaves 6 paid lanes empty. The pick
is `choose_block`: least packed cost per committed token. Below 16, the trade
is all in τ.

The public drafter `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` was trained at
block 10. DFlash runs any block at inference, but its attention is
bidirectional, so the extra mask tokens shift every draft, not only the new
tail. Their Table 8 (Math-500, 8-layer drafters): trained 8 / run 16 gave τ 5.02
vs 5.21 at 8, while trained 16 / run 16 gave 6.33. Measure before switching:

```bash
# GPU, pip install "dflash[local]" datasets
python speculative-decoding/dflash_fhe/block_sweep.py --blocks 8,10,12,16 --datasets gsm8k,humaneval
# Engaging (from the repo root)
sbatch speculative-decoding/dflash_fhe/block_sweep.sbatch
```

It reports tokens per round, full-block rate, output agreement with block 10,
and packed cost per token per block size.

Output agreement is not a correctness check. In bf16, every speculative block
(10, 12, 16) leaves plain greedy decoding on about half of 512-token outputs, each
time at a near-tie one bf16 step wide (logit gap 0.125); in fp32 blocks 10 and 16
match plain greedy exactly. `diverge_probe.py` / `diverge_probe.sbatch` reproduce
this.

## What not to do

Do **not** implement the encrypted drafter as 16 Perseus decode sessions. That
throws away the only reason speculation amortizes FHE. Use Perseus's prefill
path (`Chunks(..., bidir=True)`) for the draft residual and keep context K/V as
a prefix / cache, matching DFlash's `concat(k_ctx, k_noise)` attention.

## The drafter under Perseus CKKS: measured

The 5-layer drafter now runs end to end on Perseus's CPU twin (fakecap, `N = 32768`, complex packing, the
Llama decode runtime line at `tH = 256`). `perseus_layer.py` fixes `examples/llama/dflash.py` (gammas folded
into the next linear, with a second K/V encoding for the unnormalized context rows; Llama's scale
conventions; Q real, K + iV fused, output-packed MLP; BOS K/V as a plaintext prefix; draft-only queries).
It needs `perseus_prefill.patch` on `perseus/impl/prefill.py` (`prefill_attention(q0=...)` and the
bidirectional BOS prefix).

Inputs: one GSM8K prompt plus the target's greedy continuation, context `C = 129` (BOS + 128 rows),
real fused context rows and block inputs (`capture_acts.py`, job 31401211).

**Accuracy.** Every tap (ln1, q, k, v, q/k norms, attention, out + residual, ln2, gate, up, glu,
down + residual) matches the float64 mirror (same approximations: `perseus.examples.llama.ref`) to
≤ 2.5e-15 relative error on every layer, for b = 16 and b = 10. The twin computes in exact floating
point, so this checks the packing, scales, masks and approximations, not CKKS noise (only a device run
would show that). Against the exact float64 layer:

| step | twin vs exact (max over 5 layers) | step | twin vs exact |
| --- | --- | --- | --- |
| ln1 / q / k / v | 7.1e-7 | attn | 2.2e-6 |
| q_norm | 1.5e-8 | out + residual | 4.6e-7 |
| k_norm (draft / context) | 6.0e-9 / 8.4e-9 | ln2 / gate / up | 4.6e-7 / 7.8e-7 / 8.5e-7 |
| layer output | 1.6e-6 to 2.0e-6 | glu | 3.8e-6 |

The exact reference matches the HF drafter in fp32 to 6e-7 per layer. After 5 layers the twin's drafts
equal the exact, mirror and HF fp32 drafts on all 15 (b = 16) and 9 (b = 10) positions.

**Bootstraps** per layer (5 layers = one draft round), C = 129. "Capture" is the twin's reactive policy;
"plan" is `make_plan.sh` (decode recipe, sparse routes 256 and 1) on that capture. Slot counts are
dense / 256-slot / 1-slot.

| b | queries | context K/V | capture per layer (L0..L4) | capture total (dense / 256 / 1) | plan per layer (L0..L4) | plan total (dense / 256 / 1) |
| --- | --- | --- | --- | --- | --- | --- |
| 16 | draft only | recomputed | 507 545 573 525 501 | 2651 (784 / 1867 / 0) | 89 131 111 124 111 | **566** (235 / 331 / 0) |
| 16 | all (dflash.py) | recomputed | 811 833 861 829 805 | 4139 | 249 323 ? 284 ? (partial) | |
| 16 | draft only | cached | 173 245 241 241 233 | 1133 (722 / 411 / 0) | 49 67 63 60 63 | **302** (161 / 141 / 0) |
| 10 | draft only | recomputed | 507 545 573 525 501 | 2651 | 89 131 ? ? ? (partial, floored) | |
| 10 | all | recomputed | 811 833 861 829 805 | 4139 | 247 ? ? ? ? (partial, floored) | |

Context length (b = 16, draft only, recomputed): C = 65 captures 1833 and plans **406** (81 per layer;
171 / 235 / 0); C = 257 captures 4217 and plans 135 201 165 194 for layers 0-3 (layer 4 pending).

The b = 10 graphs carry all-zero ciphertexts (layer 0's mask rows; the 6 empty lanes of the second
query chunk) that the planner refuses to refresh, so they are planned with those magnitudes floored
(`graph_tools.py floor --block -1`): an upper bound. Rows marked partial were still planning when
these numbers were taken; the plans finish in `perseus-dflash/bootstrap_placements/dflash_<config>`
and `count_bts.py` writes `counts.json` next to each graph.

What drives the counts:

- Recomputing the context K/V costs about 50 planned bootstraps per layer, almost all in the context
  rows' k_norm (16 real chunks of 8 rows each). With a per-layer K/V cache (extended by the accepted
  tokens each round) a layer costs about 60. The `--kv cached` run feeds the cache as fresh ciphertexts,
  so it leaves out whatever the cache update itself costs.
- Draft-only queries skip the softmax on the 16 context query chunks; `dflash.py`'s zero queries on
  every context chunk cost 160 to 190 more planned bootstraps per layer (layers 0, 1, 3: 249 vs 89,
  323 vs 131, 284 vs 124).
- No bootstrap lands on the 1-slot route: every sparse refresh is 256-slot (per-head values).
- b = 10 and b = 16 fill the same ciphertext (2 query chunks); their circuits differ only in lanes.

For comparison (shipped Llama-3.1-8B plans): decode 13.2 per layer, 64% sparse; prefill of 128 tokens
139 per layer, 1.5% sparse.

**Not measured: GPU latency.** Perseus's device path runs planned programs only, and this circuit's
dense linears (Cachemir BSGS per token pair) name about 8,000 distinct weight plaintexts per layer, each
used once per token pair (65,540 plaintext products per layer with cached K/V). Resident on the device
that is tens of GB per layer; the decode's streamed-weight driver (`StreamedPlannedRun`) or the prefill's PCMM linears would
be needed, and neither is wired to this circuit yet.

Run it (Engaging, from the repo root; graphs under `$S/dflash-graphs`, plans under
`perseus-dflash/bootstrap_placements`):

```bash
sbatch speculative-decoding/dflash_fhe/capture_acts.sbatch --ctx 129 --blocks 16,10
sbatch speculative-decoding/dflash_fhe/twin.sbatch --b 16 --capture $S/dflash-graphs/b16_draft --out twin_b16.json
sbatch speculative-decoding/dflash_fhe/plan.sbatch $S/dflash-graphs/b16_draft dflash_b16_draft
```

`twin.py` flags: `--all-queries`, `--kv cached`, `--ctx C` (tiles the captured rows), `--layers`,
`--no-taps`. b = 10 needs `PREP="floor <graph> <graph>_f --block -1"` (see `graph_tools.py`).

## Module map

| file | role |
| --- | --- |
| `geometry.py` | `DraftGeom`, pack/unpack, `perseus_sites`, `choose_block` |
| `draft_block.py` | block ids / positions, encrypted token 0 + plaintext mask block, greedy acceptance |
| `per_head_norm.py` | Qwen3 `q_norm` / `k_norm` on the `tH` ladder |
| `block.py` | float64 DFlash layer reference + `packing_plan` |
| `block_sweep.py`, `block_sweep.sbatch` | GPU τ-vs-block sweep scored with the packed cost |
| `diverge_probe.py`, `diverge_probe.sbatch` | why outputs differ across block sizes (bf16 near-ties) |
| `capture_acts.py`, `capture_acts.sbatch` | real drafter activations (fused context, block inputs, per-layer outputs, drafts) |
| `perseus_layer.py` | the encrypted drafter layer on Perseus + float64 exact and mirror references |
| `perseus_prefill.patch` | the Perseus `prefill.py` changes it needs (`q0`, bidirectional BOS prefix) |
| `twin.py`, `twin.sbatch` | 5 layers on the CPU twin: taps vs references, drafts, graph capture |
| `plan.sbatch`, `count_bts.py`, `graph_tools.py` | planner run and per-layer bootstrap counts by slot count |

## Tests

```bash
python -m pytest speculative-decoding/dflash_fhe/test_cpu.py -q
```
