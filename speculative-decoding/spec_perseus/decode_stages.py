"""run_decode with every planned stage timed alone (device sync, Program.run, device sync): the decode's per-layer
times and its tail (final RMSNorm + LM head) apart.

    python spec_perseus/decode_stages.py <run_decode args>        # prints [stages] pos<p> tail=<s> layers=<s> ...
"""
from __future__ import annotations

import sys
import time

from perseus.impl import driver


class Timed:
    def __init__(self, prog, fhe, key, out):
        self._p, self._fhe, self._key, self._out = prog, fhe, key, out

    def __getattr__(self, name):
        return getattr(self._p, name)

    def run(self, *a, **kw):
        self._fhe.device_sync()
        t0 = time.time()
        r = self._p.run(*a, **kw)
        self._fhe.device_sync()
        self._out[self._key] = time.time() - t0
        return r


def main(argv):
    Run = driver.StreamedPlannedRun
    setup, token = Run.setup, Run.token

    def setup_timed(self, rows, *a, **kw):
        r = setup(self, rows, *a, **kw)
        self.stage_s = {}
        for c in self.classes.values() if isinstance(self.classes, dict) else self.classes:
            c["progs"] = {k: Timed(p, self.fhe, k, self.stage_s) for k, p in c["progs"].items()}
        return r

    def token_timed(self, t, rows, *a, **kw):
        self.stage_s.clear()
        r = token(self, t, rows, *a, **kw)
        n = self.n
        layers = sum(v for k, v in self.stage_s.items() if isinstance(k, int) and k < n)
        tail = self.stage_s.get(n)
        print(f"[stages] tok{t} tail={tail if tail is None else round(tail, 4)} layers={layers:.4f} "
              f"max_layer={max((v for k, v in self.stage_s.items() if isinstance(k, int) and k < n), default=0):.4f}",
              flush=True)
        return r

    Run.setup, Run.token = setup_timed, token_timed
    from perseus.examples.llama import run_decode
    return run_decode.main(argv)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
