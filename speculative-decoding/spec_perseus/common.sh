# Shared setup of the spec_perseus jobs (sourced): paths, the target checkpoint, the verify runtime.
S=/orcd/scratch/orcd/011/iwk
P=$S/perseus-spec
R=$S/spec-runs
W=$R/windows
MODEL=unsloth/Llama-3.1-8B-Instruct
export HF_HOME=$S/hf HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 PERSEUS_DECODER=$MODEL
export PERSEUS_LLAMA_CACHE=$S/hf/perseus/llama_slots
# triton (torch's CUDA path) compiles a helper against Python.h, which the system python3.12 lacks
export C_INCLUDE_PATH=/orcd/software/core/001/pkg/miniforge/25.11.0-0/include/python3.12${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}
cd "$P"
source .venv/bin/activate
PY=$P/.venv/bin/python

# The verify runtime: the shipped llama31_8b_prefill128 runtime line without CCMM attention, GQA blocks, paging, the
# last-query cut and the warm-up (LlamaSpec's blocked path: one head group of 4096 channels, the generic attention on a
# K / V cache), without the rd pass's per-output raises (sized on the 8-group geometry) and the packed attention
# reductions (PF_ATTN_PACK: kv_prefix is untested there).
SHIPPED=bootstrap_placements/llama31_8b_prefill128/PLAN_CMD.txt
DROP='^(PF_ATTN|PF_GQA|PF_KV_SHARE|PF_ATTN_PACK|PF_SINC_[A-Z0-9_]+|PF_SM_UNPACK_FOLD|PF_SM_R_[A-Z_]+|PF_CCMM_[A-Z_]+|PF_SM_PAIR[A-Z_]*|PF_PAGED[A-Z_]*|PF_SM_EXP_EPS|PF_WARMUP|PF_LAST_QUERY|PF_PCMM_RAISE_OUT|PF_EVICT_ALL_BELOW_GB|PF_MASK_HOST_CACHE|FIDESLIB_CCMM_ASYNC)='
RT_VERIFY="$(sed -n 's/^runtime=//p' "$SHIPPED" | tr ' ' '\n' | grep -Ev "$DROP" | grep . | tr '\n' ' ')PF_NCH=4096"
RECIPE_VERIFY="$(sed -n 's/^recipe=//p' "$SHIPPED" | tr ' ' '\n' | grep -Ev '^PLAN_PCMM_STAMPS=' | grep . | tr '\n' ' ')"
# the shipped fit (base Llama-3.1-8B; softmax centred on the BOS sink, the verify's public prefix key) with the sites
# the Instruct checkpoint's chat activations overflow refitted on UltraChat (instruct_fit.py)
CFG_VERIFY=configs/model/approximation/llama31_8b_instruct_kc256s/configs.json

# --set KEY=VALUE for every runtime entry (the runners' plan-free fake path takes the runtime from --set)
rt_sets() { for kv in $RT_VERIFY; do printf -- '--set %s ' "$kv"; done; }

gpu_info() { nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true; }
