# FHE Optimizations for LLM Inference

We study the cost of processing encrypted prompts and generating tokens. This repository accompanies our MIT 6.5940 report.

| Experiment | What we measure | Directory |
| --- | --- | --- |
| Llama 3.1 8B | Prefill time, GPU memory and attention error | [Profiling](llama/profiling/) · [Attention](llama/) |
| GPT-2 | Effect of packing sparse bootstrap inputs on bootstrap count, prefill time and memory | [Bootstrap packing](bootstrap-packing/) |
| Speculative decoding | Tokens per round by block size, encrypted verification time and a non-interactive encrypted round | [Speculative decoding](speculative-decoding/) |

## Check the Llama results

Run this from the repository root with Python 3.9 or later. It checks the saved measurements and writes 13 paired comparisons to `llama/build/saved.csv`. No GPU or model download is needed.

```sh
./llama/run.sh check
```

## Run encrypted attention

On Linux with an NVIDIA L40S, GPU-enabled Docker and [Llama 3.1 8B access](https://huggingface.co/meta-llama/Llama-3.1-8B), set `HF_TOKEN` in your shell. Then run the following commands.

```sh
./llama/setup.sh
./llama/run.sh
```

The default run compares two attention circuits on three keys and writes `llama/build/combined/summary.csv`. See the [Llama guide](llama/) for the other comparisons and the [profiling guide](llama/profiling/) for full-model runs.

In isolated attention at 1,024 tokens, the median time fell from **403.82 s to 196.71 s**. All six evaluations met the 1% error limit. The full-model runs had large numerical errors, so these results do not establish an end-to-end speedup.

## Authors

Yajvan Ravan, Isaac Kiniti, Alex Wu and Nour Massri

The Llama experiments use [Cerium](llama/runtime/NOTICE.md). See the [Apache 2.0 license](LICENSE.txt). The GPT-2 packing and speculative-decoding experiments patch [Perseus](speculative-decoding/NOTICE.md). Those patches are covered by Perseus's Business Source License 1.1, not by Apache 2.0.
