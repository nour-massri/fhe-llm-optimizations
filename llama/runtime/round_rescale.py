"""Round single-prime rescales in the three generated comparator helpers."""

import ast
import json
import re
import shutil


HELPERS = {"softmax_128x128_vec", "attention_global_merge_max", "attention_global_within_max"}


def replace_once(source, before, after):
    if source.count(before) != 1:
        raise ValueError(f"Unexpected Cerium source near {before}")
    return source.replace(before, after)


def patch(root, folder):
    """Specialize the single-Q dispatches of a fresh build, leaving Cerium untouched."""
    tree = ast.parse((root / "benchmarks/llama/primes.py").read_text())
    primes = next(ast.literal_eval(n.value) for n in tree.body
                  if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "Primes")
    ir = (folder / "partition_0/ll.functions").read_text()
    dispatch = {}
    for index, body in re.findall(r"function(\d+) \{(.*?)\n\}", ir, re.S):
        if not re.search(r"\.type: sud\s*\n", body):
            continue
        drops = [int(n) for n in re.findall(r"\d+", re.search(r"\.sud: ([^\n]*)", body)[1])]
        if len(drops) != 1 or not 1 <= drops[0] <= 15:
            continue
        q = drops[0]
        bases = {int(n) for n in re.findall(r"\d+", re.search(r"\.bases: ([^\n]*)", body)[1])}
        if bases != set(range(q)) or primes[q] // 2 >= min(primes[:q]):
            raise ValueError(f"Unexpected rescale basis for function {index}")
        dispatch[int(index)] = q
    if not dispatch:
        raise ValueError(f"No single-prime rescales in {folder.name}")

    kernels = folder / "native-kernels"
    shutil.copytree(root / "cerium/compiler/backend/kernels", kernels)
    ntt = kernels / "fhe_ntt.cuh"
    signature = ("transpose_ntt0_internal(uint32_t *out, const uint32_t *in, const uint2 *W,\n"
                 "                        const uint32_t prime, uint32_t *shMem) {")
    code = replace_once(ntt.read_text(), signature, signature[:-3] + ", uint32_t dropped = 0) {")
    load = "local[j] = ld_nc_global(&in[read_idx + j * 16 * 1024]);"
    ntt.write_text(replace_once(code, load, load + """
    // Center the remainder before subtracting it in the retained bases.
    if (dropped && local[j] > dropped / 2)
      local[j] = prime - (dropped - local[j]);"""))

    source, header = kernels / "function.cu", kernels / "function.cuh"
    code, declarations = source.read_text(), header.read_text()
    start = code.rindex("__global__", 0, code.index("    _kernel_sud_0("))
    end = code.index("\n}", start) + 2
    kernel = replace_once(code[start:end], "_kernel_sud_0(", "_kernel_rounded_sud_0(")
    kernel = replace_once(kernel, "ntt0_sud(output_coeffs, second_input_coeffs, roots_table, modulus, shmem);",
                          "transpose_ntt0_internal(output_coeffs, second_input_coeffs, roots_table, modulus, shmem, dropped);")
    code = code[:end] + "\ntemplate<uint32_t dropped>\n" + kernel + code[end:]
    for suffix in ("", "_cugraph"):
        name = f"_function_sud{suffix}_"
        start = code.rindex("__host__", 0, code.index(name + "("))
        end = code.index("\n}", start) + 2
        body = code[start:end]
        names = {q: f"{name}q{q}_" for q in sorted(set(dispatch.values()))}
        variants = []
        for q, specialized in names.items():
            text = body.replace(name + "(", specialized + "(")
            variants.append(text.replace("_kernel_sud_0", f"_kernel_rounded_sud_0<{primes[q]}U>"))
        code = code[:end] + "\n" + "\n".join(variants) + code[end:]
        offset = declarations.index(";", declarations.index(name + "(")) + 1
        prototypes = "\n".join(v.split("{", 1)[0].strip() + ";" for v in variants)
        declarations = declarations[:offset] + "\n" + prototypes + declarations[offset:]
        table = "function_map" + suffix
        path = folder / "partition_0" / (table + ".cu")
        mapping = path.read_text()
        for index, q in dispatch.items():
            entry = f"{table}[{index}] = (void *) &{name};"
            mapping = replace_once(mapping, entry, entry.replace(name, names[q]))
        path.write_text(mapping)
    source.write_text(code)
    header.write_text(declarations)
    (folder / "rounded-sites.json").write_text(json.dumps(dispatch, indent=2))
    return kernels
