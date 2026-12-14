# Profiling Llama prefill

## Full model

Use the [Llama setup requirements](../) and run these commands from the repository root. The `--model` option also builds Cerium’s native helpers and prepares weights for all 32 blocks. Allow space for the packed weights, compiled kernels and traces.

```sh
./llama/setup.sh --model
./llama/run.sh profile
```

The profiler processes 128 tokens in eight stages of four blocks each. It passes ciphertexts between stages without decryption. The two runs write separate summaries under `llama/build/profile/`.

- `time/time32-summary.json` reports summed GPU event time and time with overlaps counted once.
- `memory/memory32-summary.json` reports simultaneous allocations and sampled device use. Releasing allocations in stages estimates GPU backing for managed weights.

These runs measure execution cost. All saved full-model runs had large hidden-state errors.

## Longer prompts

After profiling, use `./llama/run.sh shell` to open the GPU container. Run these commands inside it to compare dense and streaming schedules at 1,024 tokens.

```sh
stage="$PWD/build/profile"
for schedule in dense streaming; do
    regs=16384
    if [ "$schedule" = streaming ]; then regs=8192; fi
    build="$stage/context-build-4-8-$schedule"
    python profiling/full_program.py --root "$CERIUM_ROOT" --output "$build" \
        --tiles 8 --layers 4 --schedule "$schedule" --vregs "$regs" --reusable
    bash profiling/build_functions.sh "$CERIUM_ROOT" "$build"
done
python profiling/full_model.py --root "$CERIUM_ROOT" --stage "$stage" \
    --fixture "$stage/prefix.npz" --output build/full-1024 --contexts 1024 \
    --layers 32 --chunk-layers 4 --schedules dense streaming --reusable --share-immutable --warmups 0
```

## Cached attention

This pilot keeps encrypted keys and values across two attention calls with 128 and 129 visible tokens. Run it in the same shell.

```sh
cache="$PWD/build/cache-code"
python profiling/cache.py --root "$CERIUM_ROOT" --build "$cache" --compile
bash profiling/build_functions.sh "$CERIUM_ROOT" "$cache"
for key in 0 1 2; do
    python profiling/cache.py --root "$CERIUM_ROOT" --build "$cache" \
        --fixture build/profile/prefix.npz --trial "$key" --output "build/cache-$key"
done
```

## Native attention traces

Each schedule runs once without warmup, then again for a separate CUDA trace. The memory window includes output retrieval.

```sh
for schedule in dense streaming; do
    bash profiling/run_attention.sh "$schedule" "$CERIUM_ROOT" build/profile/prefix.npz "build/profile-$schedule"
done
```
