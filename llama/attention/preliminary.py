"""Input-boundary changes and compiled checks for the preliminary pairs."""
from ast import literal_eval
from collections import Counter
import re


def trim_qk_source(source):
    # Baseline rotates at nine limbs, rescales to eight, then starts masking/multiplication.
    # Encoder supplies the exact post-rescale scale, letting rotations start at eight limbs.
    edits = (
        ('CiphertextArgument("B",84,9)', 'CiphertextArgument("B",56,8)'),
        ('CiphertextArgument("A0",84,9)', 'CiphertextArgument("A0",56,8)'),
        ('CiphertextArgument("A1",84,9)', 'CiphertextArgument("A1",56,8)'),
        ('A0.level() - 1,128)', 'A0.level(),128)'),
        ('A1.level() - 1,128)', 'A1.level(),128)'),
        ('        Bs = Bs.rescale()\n', ''),
        ('        A0rot = A0rot.rescale()\n', ''),
        ('        A1rot = A1rot.rescale()\n', ''),
    )
    for old, new in edits:
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one native match for {old!r}")
        source = source.replace(old, new)
    return source



def kv_aliases(blocks):
    return {f"{kind}{tile}_{index}_for{row}": f"{kind}{tile}_{index}"
            for kind in ("K", "V") for row in range(blocks)
            for tile in range(row + 1) for index in range(4)}


def check_kv(directory, blocks, copied):
    inputs = {}
    destinations = set()
    for line in (directory / "inputs0").read_text().splitlines():
        match = re.fullmatch(r"\s*(i\d+)\s*\|\s*([KV]\d+_\d+(?:_for\d+)?):c([01])\s*\|\s*(\[.*\])\s*", line)
        if match:
            operand, name, component, bases = match.groups()
            if (name, component) in inputs or operand in destinations:
                raise ValueError(f"Duplicate compiled K/V destination for {name}:c{component}")
            destinations.add(operand)
            inputs[name, component] = (operand, literal_eval(bases))
    consumers = Counter()
    instructions = (directory / "functions0").read_text()
    for instruction in re.split(r"^function\d+[\t ]*\{", instructions, flags=re.M)[1:]:
        helper = re.search(r"(?m)^[ \t]*\.function_name:[ \t]*(\w+)", instruction)
        operands = re.search(r"(?m)^[ \t]*\.inputs:[ \t]*(.*)", instruction)
        if helper and operands:
            for operand in set(re.findall(r"\b(i\d+)\(", operands[1])):
                consumers[helper[1], operand] += 1
    names = kv_aliases(blocks) if copied else set(kv_aliases(blocks).values())
    if set(inputs) != {(name, component) for name in names for component in ("0", "1")}:
        raise ValueError("Unexpected compiled K/V ciphertexts")
    for (name, _), (operand, bases) in inputs.items():
        is_key = name[0] == "K"
        helper = "matmul_ct128x128_ct128x128" + ("_transpose" if is_key else "")
        tile = int(name.split("_", 1)[0][1:])
        count = (2 if is_key else 1) * (1 if copied else blocks - tile)
        if bases != list(range(9 if is_key else 10)) or consumers[helper, operand] != count:
            raise ValueError(f"Unexpected RNS basis or consumers for {name}")
    return {"kv_ciphertexts": len(names),
            "kv_coefficient_bytes": sum(len(bases) * 65536 * 4 for _, bases in inputs.values())}


def check_qk(directory, blocks, limbs):
    inputs = re.findall(r"(?m)^[ \t]*i\d+[ \t]*\|[ \t]*[QK]\d+_\d+:c[01][ \t]*\|[ \t]*(\[.*\])",
                        (directory / "inputs0").read_text())
    if len(inputs) != 40 * blocks or any(literal_eval(bases) != list(range(limbs)) for bases in inputs):
        raise ValueError("Unexpected compiled Q/K ingress")
    return {"qk_ciphertexts": len(inputs) // 2, "qk_limbs": limbs,
            "qk_coefficient_bytes": len(inputs) * limbs * 65536 * 4}


def input_contract(path):
    """Compare named inputs by descriptor and RNS bases across register schedules."""
    stream = None
    fields = []
    for line in path.read_text().splitlines():
        if line.endswith(" Stream:"):
            stream = line
        elif " | " in line and stream in (
            "Ciphertext Stream:", "Plaintext Stream:", "Scalar Stream:", "Evalkey Stream:"
        ):
            _, descriptor, basis = line.split(" | ", 2)
            fields.append((stream, descriptor.strip(), basis.replace(" ", "")))
    return sorted(fields)
