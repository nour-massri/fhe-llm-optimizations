"""Lane-packed FHE path for the DFlash drafter on Perseus layouts.

Decode puts one token on lane 0 of a Cachemir ciphertext and leaves the other
``t = N / hid`` lanes idle (or filled with replicas). Prefill already packs up to
``t`` distinct tokens into those lanes and shares Softmax / SiLU / RMSNorm /
bootstraps across them. DFlash drafts a short block of tokens in one forward with
bidirectional attention, so that block is a prefill chunk, not ``block_size``
independent decode streams.

See ``geometry.py`` for the slot math and ``README.md`` for why this is the
difference between a 16× nonlinear bill and one shared bill.
"""

from .draft_block import block_token_ids, greedy_accept  # noqa: F401
from .geometry import (  # noqa: F401
    DraftGeom,
    choose_block,
    dflash_llama31_drafter,
    llama31_8b,
    pack_cost,
    pack_rows,
    perseus_sites,
    unpack_rows,
)
from .per_head_norm import rms_norm_per_head_numpy  # noqa: F401
