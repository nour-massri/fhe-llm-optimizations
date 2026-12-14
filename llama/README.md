# Encrypted Llama prefill

We profile all 32 transformer blocks and test attention changes separately on the first block. The attention runs start from projected queries, keys and values for 1,024 WikiText-2 tokens. Timings include encrypted layout changes and exclude setup, projection and decryption.

## Setup

Run the commands below from the repository root. Use Linux, Git, Docker with GPU access and a dedicated NVIDIA L40S. With [access to Meta’s checkpoint](https://huggingface.co/meta-llama/Llama-3.1-8B), set `HF_TOKEN` in your environment for setup.

```sh
./llama/setup.sh
./llama/run.sh
```

Setup builds [Cerium](runtime/NOTICE.md) and the Python bindings, then downloads and verifies the checkpoint. To use local weights, leave `HF_TOKEN` unset and place `consolidated.00.pth`, `params.json` and `tokenizer.model` in `llama/build/Cerium/benchmarks/llama/llama_models/model_weights/Llama3.1-8B/`.

## Comparisons

Use `./llama/run.sh NAME` to select a comparison or `./llama/run.sh all` for the full table. Each row compares two configurations on the same GPU.

| Name | Control → variant | Trials |
| --- | --- | ---: |
| `preliminary` | Dense → streamed scores, copied → shared K/V, nine → eight Q/K limbs | 1 each |
| `maximum` | Reduce within each tile → merge key tiles first | 2 |
| `qk` | Native score kernel → ordinary matrix kernel with layout conversion | 1 |
| `combined` (default) | Streamed attention → both changes with 18 inverse steps | 3 |
| `self-fill` | Combined → copy the self score into future slots, alternate merge order and use 12 steps | 3 |
| `direct` | Streamed attention → self-fill on a fourth key | 1 |

Each run generates a new input fixture and saves a CSV summary and per-run JSON under `llama/build/NAME/`. For a repeat, choose a fresh directory, for example `./llama/run.sh combined build/repeat`. Paths are relative to `llama/`. For traces and full-model runs, see [Profiling](profiling/).

## Reading the results

We require relative L2 error at most 1% overall and for each of 32 heads against the same approximate circuit in FP64. A failed check still counts toward the median. The runner finishes the comparisons, saves all measurements and exits with status 2 if any fail.

| Saved comparison | Median time | Sampled peak | Pairs passing |
| --- | ---: | ---: | ---: |
| Combined | 403.82 → 196.71 s | 25,057 → 23,483 MiB | 3/3 |
| Self-fill | 196.56 → 180.15 s | 23,483 → 24,021 MiB | 2/3 |
| Direct | 403.27 → 180.07 s | 21,473 → 24,021 MiB | 0/1 |

Self-fill exceeded the limit on head 19 in trials 1 and 3 (1.051% and 1.085%). The fourth trial uses recorded per-head errors. Its decoded arrays were unavailable. Compare peaks within each row. The original combined baseline reserved 128 entry basis conversion units, while its variant and both sides of the last two comparisons reserved zero.

To plot saved attention peaks and full-model GPU times, install Matplotlib and run `python3 llama/scripts/check_results.py --plot results.png`.

To recompute the ideal arithmetic bound on the 12-step inverse, install `mpmath==1.3.0` and run `python3 llama/scripts/check_inverse_bound.py`. The bound excludes the first tile and encrypted error.

[Saved measurements](results/) · [Source hashes](results/sources.json) · [FP64 reference](attention/clear_reference.py)
