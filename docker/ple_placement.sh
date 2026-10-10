#!/usr/bin/env bash
# Decide where Qwen3.8-Flash-Next's PLE (n-gram embedding) tables live. Sourced by the runners.
#   KVC_PLE=auto (default)  keep the tables on the GPU when the whole checkpoint plus the protocol's
#                           KV cache fits within KVC_GPU_UTIL of the card, otherwise offload them to
#                           the CPU worker (VLLM_PLE_CPU_OFFLOAD=1)
#   KVC_PLE=gpu | cpu       force one placement
# Needs `python` with torch and a visible GPU for the automatic decision.
kvc_ple_placement() {
    local model=${KVC_MODEL:?KVC_MODEL is not set}
    local choice=${KVC_PLE:-auto}
    local weights= total= util=${KVC_GPU_UTIL:-0.90} headroom=$((20 * 1024 * 1024 * 1024))
    case $choice in
        cpu) export VLLM_PLE_CPU_OFFLOAD=1 ;;
        gpu) export VLLM_PLE_CPU_OFFLOAD=0 ;;
        auto)
            weights=$(python - "$model" <<'PY'
import glob, os, sys
print(sum(os.path.getsize(path) for path in glob.glob(os.path.join(sys.argv[1], "*.safetensors"))))
PY
)
            total=$(python -c 'import torch; print(torch.cuda.get_device_properties(0).total_memory)')
            if [[ ! $weights =~ ^[0-9]+$ || $weights -eq 0 || ! $total =~ ^[0-9]+$ ]]; then
                echo "error: could not size the checkpoint ($model) or the GPU for the PLE placement; set KVC_PLE=gpu or cpu" >&2
                return 1
            fi
            if python -c "import sys; sys.exit(0 if $util * $total >= $weights + $headroom else 1)"; then
                export VLLM_PLE_CPU_OFFLOAD=0
            else
                export VLLM_PLE_CPU_OFFLOAD=1
            fi
            ;;
        *)
            echo "error: KVC_PLE must be auto, gpu or cpu (got $choice)" >&2
            return 2
            ;;
    esac
    echo "PLE placement: KVC_PLE=$choice -> VLLM_PLE_CPU_OFFLOAD=$VLLM_PLE_CPU_OFFLOAD" \
        "(checkpoint=$(( ${weights:-0} / 1073741824 )) GiB, gpu=$(( ${total:-0} / 1073741824 )) GiB, util=$util, headroom=$(( headroom / 1073741824 )) GiB)"
}
