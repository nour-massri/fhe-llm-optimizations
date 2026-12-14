"""Generate and build Cerium's vector bootstrap with centered ground lifts."""

import argparse
import os
from pathlib import Path
import re
import subprocess
import sys

NAME = "bootstrap_32K_35lvl_t1_vec"
GROUND = 204865537 * 205651969
HELPER = f"""
__device__ __forceinline__ uint32_t centered_ground_mod_read(
    uint32_t lo, uint32_t hi, uint32_t p, uint32_t ratio, uint32_t k) {{
    constexpr uint64_t ground = {GROUND}ULL;
    const uint64_t value = (static_cast<uint64_t>(hi) << 32) | lo;
    const bool negative = value > ground / 2;
    const uint64_t magnitude = negative ? ground - value : value;
    const uint32_t residue = barrett_reduce_u64_u32(magnitude, p, ratio);
    return negative && residue != 0 ? p - residue : residue;
}}
"""
KERNEL = re.compile(r"__global__ static void _kernel_(15|26)\(.*?\n\}", re.S)


def center(partition):
    patches = {}
    touched = []
    for path in sorted(partition.glob("*.cu")):
        code = path.read_text()

        def replace(match):
            kernel = match[0]
            if kernel.count("mod_read_2(") != 1:
                raise ValueError(f"Unexpected ground lift in {path}, kernel {match[1]}")
            touched.append(int(match[1]))
            return kernel.replace("mod_read_2(", "centered_ground_mod_read(")

        patched = KERNEL.sub(replace, code)
        if patched != code:
            position = patched.index("__global__")
            patches[path] = patched[:position] + HELPER + patched[position:]
    if sorted(touched) != [15, 26]:
        raise ValueError(f"Expected ground-lift kernels 15 and 26, found {touched}")
    for path, patched in patches.items():
        path.write_text(patched)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cerium", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    llama_dir = args.cerium.resolve() / "benchmarks/llama"
    sys.path.insert(0, str(llama_dir))
    import llama_cerium as llama

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    llama.configureBootstrapLVL(52)
    program = llama.CeriumProgram("centered_bootstrap", rns_bit_size=28, num_gpus=1)
    with program:
        llama.bootstrap_32K_35lvl_t1_vec_function()
    os.environ.update(CERIUM_REDUCTION_REWRITE="0", CERIUM_PRINT_GRAPHS="0",
                      CERIUM_BLOCK_SIZE="1024", CERIUM_HORIZONTAL_FUSION="1")
    llama.cerium_compile_function(program.get_functions()[NAME], 1, 4096, 64, str(output) + "/")
    generated = output / NAME
    center(generated / "partition_0")
    subprocess.run(
        ["make", "-C", str(llama_dir), "build_dir", "output_dir", f"FNAME={NAME}", f"DIR={generated}"],
        check=True,
    )
    subprocess.run(
        ["make", "-C", str(llama_dir), "-j", str(args.jobs), "all", f"FNAME={NAME}",
         f"DIR={generated}", "CUDA_ARCHITECTURES=89", "CXX=g++-12"],
        check=True,
    )


if __name__ == "__main__":
    main()
