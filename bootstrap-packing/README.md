# GPT-2 bootstrap packing

[Perseus](NOTICE.md) refreshes a ciphertext whose values repeat every 512 slots with a sparse bootstrap over 512 slots. We pack two such inputs into one 1,024-slot bootstrap and measure GPT-2 prefill of 128 tokens across all 12 blocks.

## How a pack works

For $N = 65{,}536$, a 512-slot input $a$ uses only powers of $X^{64}$. For a second input $b$ at the same level, $c = a + X^{32}b$ is a valid 1,024-slot input. After one bootstrap, a rotation $\rho$ by 512 slots fixes $a$ and negates $X^{32}b$, so

$$a = \tfrac12\bigl(c + \rho(c)\bigr), \qquad b = \tfrac12 X^{-32}\bigl(c - \rho(c)\bigr).$$

A pack trades two 512-slot refreshes for one 1,024-slot refresh, one key-switched rotation and a few additions and monomial products. Before modular reduction, Perseus divides each input by $2^f$, with the exponent $f$ set per refresh from the input's magnitude. Packing can double the magnitude, so a pack uses the larger member's exponent plus one. Members at different levels must be brought to a common level at a matching scale. Our first version kept the old scale, and top-1 agreement fell to 0 of 128 until we fixed it.

## Results

All numbers below can be printed from the saved logs in [`results/`](results/):

```sh
python3 bootstrap-packing/scripts/check_results.py
```

**Route costs.** The table gives Perseus bootstrap routes on an A100 (`pc-bench bts --all`). Sparse routes return at level 24, and key-switching tables cover eight raise-drop variants.

| Route | ms, one ciphertext | ms each, batch of 8 | Tables |
| --- | ---: | ---: | ---: |
| Dense | 44.6 | 28.8 | |
| 512 slots | 31.6 | 27.0 | 6.0 GB |
| 1,024 slots | 46.0 | 44.5 | 23.3 GB |
| 2,048 slots | 122.3 | 117.9 | 92.6 GB |

**Packing before placement ([`perseus-capture.patch`](perseus-capture.patch)).** On the CPU simulator, packing the layer-norm refreshes cut captured bootstraps from 1,027 to 908 with the same top-1 and KL. After the planner placed refreshes, the GPU run on an A100 instead had 690 bootstraps against 576. Prefill slowed from 17.51 to 20.43 s, and top-1 agreement fell to 95 of 128 tokens. Unpacking consumed a level, so the planner added refreshes.

**Packing after placement ([`perseus-planned.patch`](perseus-planned.patch)).** Here the planner first places refreshes, then [`plan/packs.py`](perseus-planned.patch) groups refreshes on the 512-slot route. The compiler packs a group only if the packed refresh meets every member's planned level, so the refresh count never grows. Members whose scaling exponents differ by more than 3 are not paired, because the smaller member would lose too much precision. Of the 576 bootstraps, 127 are sparse placements that can be packed. Dense refreshes and the 180 bootstraps on matrix-product outputs cannot. Pairing greedily in program order formed 24 packs. An exact search over pairings, subject to the same dependency checks, formed 49. That is the most the dependencies within each block allow.

| Plan | Bootstraps | Top-1 | Median KL | Prefill |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 576 | 127/128 | 1.29e-5 | 6.36 s |
| Greedy pairing, 24 packs | 552 | 127/128 | 1.27e-5 | 6.35 s |
| Exact pairing, 49 packs | 527 | 127/128 | 1.18e-5 | 6.64 s |

These runs used an RTX PRO 6000 with CUDA graphs, and each value is the median of three. Packing cut free GPU memory from 39.7 to 19.3 GB because the 1,024-slot route has its own keys and tables. Running the baseline's operations in the packed order, without packing, slowed prefill from 6.43 to 6.69 s (both without CUDA graphs, in separate jobs). To form a pack, the compiler holds back work downstream of the first member until the second exists, which serializes attention heads that previously ran interleaved. Each pack saves about 10 ms on an A100, so the reordering costs as much as the packs save.

**Limits.** The 49-pack run also ran the `--check` reference, which may add time outside the timed region. The route benchmark used an A100, while the prefill timings used an RTX PRO 6000. Timings cover the 12 blocks and exclude GPT-2's final layer norm and LM head. The scripts' `--tail` runs, which add them as encrypted stages, fail to compile on the baseline and packed plans alike, because the plans were made without the tail.

## Run

The scripts target the MIT Engaging cluster with Slurm. Paths under `/orcd/scratch/orcd/011/iwk` are ours, so change them at the top of each script. In a Perseus checkout at `d1728ff6`, apply both patches in order:

```sh
git apply perseus-capture.patch
git apply perseus-planned.patch
```

| Script | What it runs |
| --- | --- |
| `pack-ln.sbatch`, `pack-e2e.sbatch` | Packing before placement: bootstrap counts on the CPU simulator, then planned prefill on a GPU. Both are added by `perseus-capture.patch` |
| [`run/plan-pack-check.sbatch`](run/plan-pack-check.sbatch) | One pack, one refresh and the unpack on the GPU, with the decrypted error at each step |
| [`run/plan-pack-graphs.sbatch`](run/plan-pack-graphs.sbatch) | Baseline against packed plan with CUDA graphs, three repeats each |
| [`run/plan-pack49.sbatch`](run/plan-pack49.sbatch) | The 49-pack plan from the exact pairing |
| [`run/plan-pack-defer.sbatch`](run/plan-pack-defer.sbatch) | The baseline's operations in the packed order, without packs |
