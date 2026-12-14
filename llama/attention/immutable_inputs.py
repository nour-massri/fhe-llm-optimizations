"""Share identical logical plaintext/key inputs without changing attention arithmetic."""

import ast
from hashlib import sha256
import json


def calls(directory):
    return [line.strip() for line in (directory / "calls").read_text().splitlines()
            if line.strip() and line.strip() not in ("{", "}") and not line.lstrip().startswith("#")]


def plan(compiled, names):
    owners, mappings = {}, {}
    for name in sorted(names):
        path = compiled / name / "inputs0"
        original = path.read_text()
        kept = []
        active = False
        grouped = {}
        for line in original.splitlines(keepends=True):
            if line.strip() == "Input Stream:":
                active = True
            elif line.strip() == ";":
                active = False
            parts = [part.strip() for part in line.split("|")]
            if active and len(parts) == 3 and parts[0].startswith(("p", "k")):
                term, descriptor, encoded_bases = parts
                bases = ast.literal_eval(encoded_bases)
                keys = [(term[0], descriptor, base) for base in bases]
                if all(key in owners for key in keys):
                    for base, key in zip(bases, keys):
                        source_name, source_term = owners[key]
                        grouped.setdefault(source_name, {})[f"{term}({base})"] = source_term
                    continue
                for base, key in zip(bases, keys):
                    owners.setdefault(key, (name, f"{term}({base})"))
            kept.append(line)
        path.with_name("inputs0.original").write_text(original)
        path.write_text("".join(kept))
        mappings[name] = grouped
    report = {"policy": "same logical key descriptor and RNS base within one encryption context; same named plaintext and period",
              "mappings": mappings,
              "modified_inputs_sha256": {name: sha256((compiled / name / "inputs0").read_bytes()).hexdigest() for name in names}}
    (compiled / "immutable-layout.json").write_text(json.dumps(report, indent=2) + "\n")
    return mappings


def prepare(runtime, context, compiled, entry, names, raw, cache=None, aliases=None):
    program = runtime.FusedKernelProgram(context, str(compiled), entry)
    functions = program.prepare_functions(1, {"default": {"use_cudagraph": "False"}}, raw)
    mappings = plan(compiled, names)
    for name in sorted(names):
        function = functions[name]
        function.copy_inputs_to_device(str(compiled / name / "inputs"), 1)
        function.create_remapable_offsets(str(compiled / name / "inputs_remapable"), 1)
        for source, mapping in mappings[name].items():
            function.share_immutable_inputs_from(functions[source], mapping)
        function.release_input_staging()
    if cache is not None:
        cache.attach(functions, aliases)
    visited = set()

    def create(name):
        if name in visited:
            return
        for child in calls(compiled / name):
            create(child)
        if name in (entry, "silu"):
            functions[name].create_program_multithread()
        else:
            functions[name].create_cuda_graph()
        visited.add(name)

    create(entry)
    return program, functions
