#!/bin/bash
# perseus-spec's venv (login node: pip needs the network). Versions follow dflash-accept's working venv.
set -euo pipefail
S=/orcd/scratch/orcd/011/iwk
cd "$S/perseus-spec"
export PIP_CACHE_DIR=$S/pip
[ -x .venv/bin/python ] || /usr/bin/python3.12 -m venv .venv
.venv/bin/pip install -q -U pip
.venv/bin/pip install -q "maturin>=1.7,<2" numpy networkx pytest "scipy>=1.17" safetensors huggingface_hub \
    "transformers==5.15.0" "datasets>=2.19" tqdm mpmath hydra-core omegaconf
.venv/bin/pip install -q torch==2.13.0 --index-url https://download.pytorch.org/whl/cu130
.venv/bin/python -c "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__)"
