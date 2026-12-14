# Cerium

The runtime overlay and build scripts use CMU-CAOS Cerium at revision
`6b487041f69bcd04fb2138b8be87635ddeb128d6`. The overlay modifies headers and
Python wrapper source from that checkout at build time. The centered
bootstrapping script modifies the generated CUDA source for two ground-basis
lift kernels.

Cerium copyright (c) 2026 Siddharth Jayashankar. All rights reserved.
Cerium is distributed under the [Apache License, Version 2.0](../../LICENSE.txt).

[Upstream Cerium source](https://github.com/CMU-CAOS/Cerium/tree/6b487041f69bcd04fb2138b8be87635ddeb128d6)

The optional comparator replay modifies a private build copy of Cerium's
`fhe_ntt.cuh`, `function.cu`, `function.cuh` and generated dispatch tables.
The timing experiments use the original rescale kernels.
