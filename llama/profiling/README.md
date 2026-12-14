# Profiling encrypted inference · Section 3

We ran all 32 blocks of Llama 3.1 8B on an NVIDIA L40S with a ring degree of 65,536, 32,768 complex slots and 32-bit residues. The server handles groups of four blocks, passing RNS ciphertexts between the eight stages without decryption. Section 4 uses the [same prompt and model](../) for isolated attention.

## Inspect the measurements

Run `./llama/run.sh check` from the repository root to verify the saved data and generate `llama/build/report/profile.csv`. The table below shows the two dense runs in Figure 4. Each length was measured once, without controlling the host cache.

| Tokens | Wall time (s) | Weight staging (s) | Encrypted compute (s) | Preparation (s) | Other (s) | Peak (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 3,209.50 | 1,888.70 | 976.64 | 269.89 | 74.27 | 44.39 |
| 1,024 | 20,270.22 | 1,703.96 | 17,952.87 | 511.10 | 102.29 | 44.39 |

[Online wall time](../results/pipeline.json) runs from token IDs to the first logits, including encryption, transfers, decryption and the plaintext output head. Profiling uses separate executions. At 128 tokens, the [GPU event durations](../results/operator-all32.csv) sum to 1,002.32 s. Counting overlapping intervals once gives 947.97 s. Of 5,888 vector bootstraps, 4,096 occurred in [softmax](../results/softmax-phases-all32.csv).

Rotation keys, encoded weights and basis conversion buffers accounted for 31.6 GiB at the [128-token peak](../results/memory-at-prefill-peak.csv). We estimate GPU backing for managed weights by observing the memory released during teardown. The 1,024-token dense and streamed schedules both peaked at 44.39 GiB. [Both exhausted GPU memory](../results/capacity.json) at 1,536 tokens. All eight archived full-model runs had large hidden-state errors, so these measurements describe cost only.

## Run on a GPU

With the [setup requirements](../#run-the-experiments-on-an-l40s) in place, run

```sh
./llama/reproduce.sh model
```

This builds Cerium, prepares weights and saves a timestamped directory under `llama/build/`. After setup, `./llama/run.sh model` runs the same measurements in `llama/build/model/`. The shorter `./llama/run.sh profile` runs only the instrumented 128-token passes in `llama/build/profile/`.

| Output within the model directory | What it measures |
| --- | --- |
| `time/time32-summary.json` and `time/operator-all32.csv` | Summed GPU events, active time, nested bootstrap calls and operator costs |
| `memory/memory32-summary.json` and `memory/memory-at-prefill-peak.csv` | Simultaneous allocations and memory ownership at the peak |
| `online/profile.csv` | Separate uninstrumented timings for dense 128 and both 1,024-token schedules |
| `online/context-*/measurement.json` | Per-stage timings, sampled memory and hidden-state errors against FP64 circuit and ordinary FP32 references |

The instrumented and online passes use one synchronized evaluation per case and no warmup. We measure accuracy after timing. The online runner omits the historical 256- and 512-token sweeps and the out-of-memory cases.

## Cached attention

This pilot keeps encrypted keys and values across two attention calls with 128 and 129 visible tokens. After `./llama/run.sh profile`, open the container with `./llama/run.sh shell` and run the following commands there.

```sh
cache="$PWD/build/cache-code"
python profiling/cache.py --root "$CERIUM_ROOT" --build "$cache" --compile
bash profiling/build_functions.sh "$CERIUM_ROOT" "$cache"
for key in 0 1 2; do
    python profiling/cache.py --root "$CERIUM_ROOT" --build "$cache" \
        --fixture build/profile/prefix.npz --trial "$key" --output "build/cache-$key"
done
```

## Isolated attention traces

After setup, run `./llama/run.sh traces` from the repository root. Each case runs once without warmup and again for a separate CUDA trace. The memory window includes output retrieval. Under `llama/build/traces/`, see `dense/trace.json`, `streaming/trace.json` and `repacked/trace.json` for the event sums and interval unions. The native dense and streaming cases also produce allocation ledgers.

The native entry functions reserve 16,384 and 4,096 virtual registers. Including nested helpers, the respective pools contain 24,576 and 12,288 registers (6 and 3 GiB). Bootstraps and score products account for 81.1% of summed dense GPU time. In the separate repacked trace, conversion kernels take 1.397 s and the ordinary matrix kernel takes 44.909 s.
