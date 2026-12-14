# Encrypted Llama prefill · Sections 3 and 4

We profile [all 32 transformer blocks](profiling/) and measure attention separately in the first block. All commands below start at the repository root.

## Rebuild the report tables on a CPU

```sh
./llama/run.sh check
```

Python 3.9+ is enough. The command validates the archived measurements, including the failed trials, and writes four tables to `llama/build/report/`.

| File | Contents |
| --- | --- |
| `profile.csv` | Section 3 wall time by phase and sampled peak memory for eight full-model runs |
| `summary.csv` | All 34 attention measurements, including the nine global failures. Errors are fractions |
| `stages.csv` | Figure 9 medians, maximum matched errors in percent, speedups and changes from the previous stage |
| `comparisons.csv` | Same-key, same-GPU comparisons, including the controls for merging and repacking |

The [archived results](results/) include the [storage tests](results/preliminary.json), [per-head errors and FP64 reference energies](results/figure9.json), [diagnostic replays](results/replays.json) and [source hashes](results/sources.json). The checker also verifies earlier experiments and writes their 13 pairs to `llama/build/saved.csv`. These earlier pairs are separate from Figure 9.

## Run the experiments on an L40S

Use Linux, Git, Bash, Docker with NVIDIA GPU support and a driver compatible with the Cerium CUDA 13.3 image. The build targets compute capability 8.9. Use a dedicated L40S so other processes do not affect sampled peaks. The original jobs requested 96 GiB of host RAM for attention and 256 GiB for the full model. The model run also needs space for hundreds of GiB of encoded weights, plus build files and traces. Allow multiple hours. A single dense 1,024-token full-model pass took about 5.6 hours.

Get access to [Meta's Llama 3.1 8B checkpoint](https://huggingface.co/meta-llama/Llama-3.1-8B) and set `HF_TOKEN` in your shell. Then choose one command.

| Command | Scope |
| --- | --- |
| `./llama/reproduce.sh` | Both sections, including setup |
| `./llama/reproduce.sh attention` | Section 4 comparisons, native capacity, replays and traces |
| `./llama/reproduce.sh model` | Section 3 profiling and full-model timings |

Each run writes to a fresh `llama/build/reproduction-<UTC timestamp>/` directory. Look in `all/` for the three attention CSVs and in `model/online/profile.csv` for the full-model timing split. Each case also saves its own `measurement.json`. The runner uses the [pinned Cerium build](runtime/NOTICE.md) and generates a local fixture from the WikiText-2 test split. It does not redistribute the checkpoint.

For local weights, clone [Cerium](runtime/NOTICE.md) at the pinned revision, set `CERIUM_ROOT` to its absolute path and leave `HF_TOKEN` unset. Put `consolidated.00.pth`, `params.json` and `tokenizer.model` under `$CERIUM_ROOT/benchmarks/llama/llama_models/model_weights/Llama3.1-8B/`.

**Exit status.** A successful archive check returns 0 when all recorded outcomes agree, including known failures. Fresh attention runs return 2 after saving measurements if any global or per-head error exceeds 1%. The reproduction script continues through the other experiments in that case. A build or execution error stops the run. Full-model errors are reported separately.

## Run individual experiments after setup

Run `./llama/setup.sh` once for attention or `./llama/setup.sh --model` for both sections. Then use `./llama/run.sh NAME`. Outputs go to `llama/build/NAME/`. To keep an earlier run, choose a new path relative to `llama/`, for example `./llama/run.sh circuits build/repeat`.

| Name | Measurement |
| --- | --- |
| `circuits` (default) | Streamed, repacked and self-score circuits on keys 4–9, once in each possible order |
| `preliminary` | Dense vs. streamed, copied vs. shared K/V, nine vs. eight Q/K limbs on key 0 |
| `maximum` | Original vs. tile-first maximum at 18 steps on keys 0 and 2 |
| `qk` | Native vs. ordinary score kernel at 12 steps on keys 0, 6 and 7 |
| `all` | The four comparisons above, including all five Figure 9 stages |
| `capacity` | Native dense and streamed attention at 2,048 tokens, streamed at 4,096 |
| `replays` | Centered bootstrap at 128 tokens and nearest rounding at 1,024, with identical serialized inputs within each pair |
| `traces` | Dense, streamed and repacked GPU traces at 1,024 tokens |
| `profile`, `model` | [Full-model profiling and online timings](profiling/) |

The older `combined`, `self-fill` and `direct` commands reproduce the earlier two-circuit tests. The [capacity archive](results/capacity.json) records out-of-memory attempts. The automated runs skip configurations that exhausted the GPU.

## Read Figure 9

We start at token offset 8,192 in WikiText-2 and include the start token in each length. The batch has one prompt, 32 query heads, eight shared K/V heads, head width 128 and 128-token tiles. Each synchronized call starts from projected Q, K and V. Timing includes layout conversion, score formation, approximate softmax and the value product. Setup, projection and decryption are excluded. We request memory samples every 20 ms through output retrieval.

| Stage (Newton steps after tile one) | Keys | Time (s) | Peak (MiB) | Bootstraps | Global | Worst head | vs. exact softmax |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense (12) | 0 | 403.75 | 28,129 | 3,600 | 0.101% | 0.183% | 2.502% |
| Stream (12) | 0 | 403.56 | 25,055 | 3,600 | 0.101% | 0.183% | 2.502% |
| Merge (18) | 0, 2 | 318.37 | 25,191 | 2,368 | 0.151% | 0.877% | 2.456% |
| Repack (18) | 6, 7, 8 | 196.55 | 23,483 | 2,368 | 0.139% | 0.732% | 2.461% |
| Self + swaps (12) | 6, 7, 8 | 180.11 | 24,021 | 2,032 | 0.110% | 0.542% | 2.403% |

Time, peak and error versus exact causal softmax are medians. Global and worst-head errors are maxima against the [matching FP64 circuit](attention/clear_reference.py). The relative L2 limit is 1% globally and in every head. Error against exact softmax also includes approximation error and does not determine pass status.

**Why the keys differ.** Dense and streamed replay the same ciphertexts. The merge row uses two trials. The final two rows use only keys where all three streamed circuits passed. In the six-key experiment, all three failed globally on keys 4, 5 and 9. The streamed control on the three passing keys took 403.37 s and peaked at 21,471 MiB. Fresh encryptions can change the errors. The script selects passing keys from each new run. If none pass, it saves the individual results and omits the five-stage table.

**How to isolate each change.** Entry buffer reservations and inverse steps vary across the five rows. Use `comparisons.csv` for the paired effects.

- [Streaming](attention/circuit.py) reduces live score tiles from 36 to eight at 1,024 tokens. The entry function reserves 16,384 virtual registers for dense and 4,096 for streamed attention. Decrypted outputs matched byte for byte. At 2,048 tokens, native peak memory fell from 42.36 to 28.36 GiB. Only streaming fit at 4,096.
- [Merging key tiles first](attention/reordered_softmax.py) saves 1,568 vector bootstraps with 18 steps in both arms. Six extra Newton steps cost 336 calls relative to the 12-step control. The first tile always uses six steps.
- [Repacking scores](attention/qk_level7.py) alone cuts median time by 30.2% and raises peak memory by 8.7%. The combined circuit also scales the denominator eightfold before refresh, undoes that factor afterward and reserves fewer buffers than the merge row.
- [Copying self scores into future slots](attention/qk_circuit.py) and alternating merge operands allow 12 later steps. This saves another 8.4% in time and increases peak memory by 2.3%.

## Diagnose numerical failures

With identical encrypted inputs, [centering the bootstrap lift](runtime/center_bootstrap.py) lowered matched error from 11.322% to 0.307% at 128 tokens. On a separate 1,024-token replay using key 5, [rounding comparator rescales to nearest](runtime/round_rescale.py) reduced corrupted output ciphertexts from 120 to four out of 128. Both outputs still failed. We counted an output as corrupted when its maximum decoded magnitude exceeded 10²⁰. Neither diagnostic contributes timing samples to Figure 9.

To plot the saved storage pairs and full-model operators, install Matplotlib and run `python3 llama/scripts/check_results.py --plot results.png`. To check the ideal 12-step inverse bound, install `mpmath==1.3.0` and run `python3 llama/scripts/check_inverse_bound.py`. The bound excludes the first tile and encrypted error.
