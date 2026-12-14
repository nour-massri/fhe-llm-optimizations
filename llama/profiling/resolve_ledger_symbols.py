"""Resolve saved relative addresses against the exact runtime library on Engaging."""
import argparse
from hashlib import sha256
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("ledger", type=Path)
parser.add_argument("runtime", type=Path)
args = parser.parse_args()
frames = sorted(set(re.findall(r"libCeriumRuntime\.so@([0-9a-f]+):", args.ledger.read_text())))
addresses = [f"0x{value}" for value in frames]
symbols = subprocess.check_output(["addr2line", "-f", "-C", "-e", str(args.runtime), *addresses],
                                  text=True).splitlines()
assert len(symbols) == len(addresses) * 2
for i, address in enumerate(addresses):
    print(f"{address}\t{symbols[2*i]} [{symbols[2*i+1]}]")
