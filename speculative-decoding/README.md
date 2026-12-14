# Speculative decoding

We pair the public [DFlash drafter](https://huggingface.co/z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat) with Llama 3.1 8B Instruct in [Perseus](NOTICE.md). One ciphertext holds 16 rows of the 4,096-wide hidden state, so a round verifies the last committed token and 15 drafts at once. We measure three things:

1. In plaintext, how many tokens a round commits at each block size.
2. How long one encrypted verify pass takes when the client chooses tokens.
3. A non-interactive round, in which the server drafts, chooses tokens, decides acceptance and updates both caches without learning how many drafts were accepted.

## Check the results

This needs Python 3.9 or later and no GPU. It prints every number in the report's speculative-decoding section from [`results/`](results/).

```sh
python3 speculative-decoding/scripts/check_results.py
```

## Results

**Block size in plaintext.** Greedy decoding in bf16 on 40 prompts per dataset, with up to 512 new tokens. Values are mean tokens committed per round, including the target's token. In Perseus, blocks of 9 to 16 rows cost the same.

| Dataset | Block 8 | Block 10 (trained) | Block 12 | Block 16 |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 4.30 | 4.49 | **4.53** | 4.48 |
| HumanEval | 4.67 | 4.98 | **5.07** | 5.06 |
| MBPP | 4.80 | 5.09 | **5.19** | 5.07 |
| MT-Bench | 3.83 | 4.02 | **4.09** | 4.03 |

At block 16, no round accepted all 15 drafts, and 0.4–1.2% of rounds committed more than 12 tokens. At block 16, 25–43% of outputs differed from block 10. Every difference came at a bf16 near-tie, and in fp32 the outputs matched plain greedy decoding ([`diverge_probe.json`](results/diverge_probe.json)).

**Approximations in the drafter.** With prompts capped at 128 tokens and 384 new tokens at block 10, we replaced RMSNorm, SiLU and softmax at all 32 sites in the drafter's five layers with Perseus's polynomial approximations for Llama. No input fell outside an approximation's fitted range, and tokens per round did not change to two decimals on any dataset ([`drafter_approximations.json`](results/drafter_approximations.json)). Adding Gaussian noise at 10% of each vector's RMS to the drafter's context features, layer outputs and logits lowered tokens per round by at most 0.11 ([`drafter_noise.json`](results/drafter_noise.json)).

| Dataset | Exact | Approximated | Noise 1% | Noise 10% |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | 4.33 | 4.33 | 4.34 | 4.26 |
| HumanEval | 4.75 | 4.75 | 4.76 | 4.65 |
| MBPP | 4.94 | 4.94 | 4.94 | 4.86 |
| MT-Bench | 3.49 | 3.49 | 3.49 | 3.40 |

**Encrypted verify pass.** Here the client decrypts the logits and chooses tokens. Times are for 16 positions on an RTX PRO 6000.

| Round | Cached tokens | Time | Drafts accepted (encrypted / simulator / plaintext) |
| --- | ---: | ---: | --- |
| MBPP 235, round 0 | 48 | 15.85 s | 0 / 0 / 0 |
| MT-Bench 49, round 2 | 64 | 16.38 s | 11 / 11 / 11 |
| MBPP 235, round 5 | 64 | 16.27 s | 8 / 8 / 8 |

One encrypted decode step took 5.24 s at a 52-token context on the same GPU type. In all three rounds, the encrypted pass's top-1 tokens matched the CPU simulator's at all 16 positions.

**Non-interactive rounds.** On an H200, two rounds on MBPP 235 committed one token and then three. All four matched plaintext greedy decoding. The rounds took 42.5 and 45.3 s, or 21.9 s per token, after 54 s of setup. Token-by-token encrypted decoding on the same H200 took 7.63 s per token, with top-1 matching plaintext at all 25 positions ([`decode_h200_32992881.log`](results/decode_h200_32992881.log)). A 45.3 s round therefore breaks even at 5.9 tokens per round; this prompt averages 5.3 in plaintext.

| Stage, round 2 | Time |
| --- | ---: |
| Target, 32 layers | 25.09 s |
| Two TFHE argmaxes over 128,256 tokens | 8.86 s |
| Drafter, 5 layers | 7.73 s |
| Draft and target LM heads | 1.49 s |
| Embeddings and inputs | 0.91 s |
| Drafter context update | 0.63 s |
| Encrypted acceptance | 0.53 s |
| Total | 45.26 s |

**Limits.** These rounds cover one prompt. The prompt's prefill ran on Perseus's CPU simulator, and the 104 stage programs were captured and planned for this prompt. Both decode baselines let the client choose each token, so they skip the encrypted argmax.

## Run

All scripts target the MIT Engaging cluster with Slurm. Paths under `/orcd/scratch/orcd/011/iwk` are ours, so change them in [`spec_perseus/common.sh`](spec_perseus/common.sh) and at the top of each `.sbatch` file. Perseus needs a CUDA 13 toolchain, and its Rust extension builds for the H200 (sm_90) and the RTX PRO 6000 (sm_120).

1. **Plaintext drafter.** These scripts are in [`dflash_fhe/`](dflash_fhe/). To run the CPU tests:

   ```sh
   python3 -m pytest -q speculative-decoding/dflash_fhe/test_cpu.py
   ```

   To run the block sweep and the divergence probe on a GPU:

   ```sh
   sbatch speculative-decoding/dflash_fhe/block_sweep.sbatch
   sbatch speculative-decoding/dflash_fhe/diverge_probe.sbatch
   ```

2. **Patched Perseus.** Clone upstream Perseus, then copy it with [`perseus.patch`](perseus.patch) applied to the cluster and build it there:

   ```sh
   PERSEUS=/path/to/perseus bash speculative-decoding/spec_perseus/sync_perseus.sh
   ```

   Then run `spec_perseus/venv.sh` on a login node and `sbatch spec_perseus/build.sbatch`. The patch also applies directly with `git apply perseus.patch` in a checkout of `d1728ff6`.

3. **Prompt windows and baseline.**

   ```sh
   sbatch spec_perseus/windows.sbatch
   sbatch --export=ALL,WIN=mbpp_235,PPS=52 spec_perseus/decode.sbatch
   ```

4. **Encrypted verify pass.** First run on the CPU simulator, then plan, then run on the GPU.

   ```sh
   sbatch --export=ALL,WIN=mbpp_235,CAP_ROUND=0 spec_perseus/spec_fake.sbatch
   sbatch -G rtx_pro_6000:1 --export=ALL,WIN=mbpp_235,CAP_ROUND=0 spec_perseus/spec_gpu.sbatch
   ```

5. **Non-interactive rounds.** `e2e_fake.sbatch` runs the whole round on the CPU simulator. `pcmm_check.sbatch` checks the sliced embedding product on the GPU against exact integers. The rounds need about 115 GB of GPU memory, so use an H200 for the last command.

   ```sh
   sbatch --export=ALL,WIN=mbpp_235,ROUNDS=2 spec_perseus/e2e_fake.sbatch
   sbatch --export=ALL,WIN=mbpp_235,ROUNDS=2,STAGES="calib capture plan" spec_perseus/e2e_plan.sbatch
   sbatch -p mit_normal_gpu -G h200:1 --export=ALL,WIN=mbpp_235,ROUNDS=2,STAGES=gpu spec_perseus/e2e_plan.sbatch
   ```

## Files

| Path | Contents |
| --- | --- |
| [`dflash_fhe/`](dflash_fhe/) | Drafter packing geometry, block sweep, divergence probe, and the drafter on Perseus's CPU simulator with its bootstrap counts ([README](dflash_fhe/README.md)) |
| [`spec_perseus/`](spec_perseus/) | Slurm jobs and helpers for the baseline, the verify pass and the non-interactive rounds. [`oblivious_round.py`](spec_perseus/oblivious_round.py) is a float64 mirror of the hidden acceptance |
| [`perseus.patch`](perseus.patch) | Perseus changes: blocked drafter, verify and round programs, TFHE token head, k-sliced PCMM, and CPU tests |
| [`results/`](results/) | Saved measurements read by `scripts/check_results.py` |
