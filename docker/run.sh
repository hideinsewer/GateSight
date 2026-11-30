#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)

usage() {
    echo "usage: docker/run.sh <27b|flashnext> [--gpu N | --gpu N,M,...] [--tag TAG] [--models DIR] [--data DIR] [--results DIR] [--cache DIR] [--dry-run] -- <command...>" >&2
    echo "  the repository is mounted at /workspace; models/, data/ and results/ default to its subdirectories" >&2
    echo "  several GPUs run the model with tensor parallelism (KVC_TP = number of GPUs); --cache keeps JIT/HF caches (default .cache)" >&2
    exit 2
}

[[ $# -ge 1 ]] || usage
kind=$1
shift
[[ $kind == 27b || $kind == flashnext ]] || usage

gpu=0
tag=
models=$ROOT/models
data=$ROOT/data
results=$ROOT/results
cache=$ROOT/.cache
dry_run=0
command=()
while [[ $# -gt 0 ]]; do
    case $1 in
        --gpu|--tag|--models|--data|--results|--cache)
            [[ $# -ge 2 ]] || usage
            case $1 in
                --gpu) gpu=$2 ;;
                --tag) tag=$2 ;;
                --models) models=$2 ;;
                --data) data=$2 ;;
                --results) results=$2 ;;
                --cache) cache=$2 ;;
            esac
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        --)
            shift
            command=("$@")
            break
            ;;
        *) usage ;;
    esac
done

[[ $gpu =~ ^[0-9]+(,[0-9]+)*$ ]] || usage
tp=$(( $(tr -cd "," <<< "$gpu" | wc -c) + 1 ))
if [[ -z $tag ]]; then
    tag=$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || true)
    tag=${tag:-dev}
fi
[[ -d $models ]] || { echo "error: models directory not found: $models" >&2; exit 1; }
# Evaluators populate missing pinned datasets through this writable mount.
mkdir -p "$data"
mkdir -p "$results"
mkdir -p "$cache"
models=$(cd "$models" && pwd -P)
data=$(cd "$data" && pwd -P)
results=$(cd "$results" && pwd -P)
cache=$(cd "$cache" && pwd -P)

if [[ $kind == 27b ]]; then
    image=kvc-qwen38-27b
else
    image=kvc-qwen38-flashnext
fi
((${#command[@]})) || command=(bash)

docker_command=(docker run --rm)
if [[ -t 0 && -t 1 ]]; then
    docker_command+=(-it)
fi
docker_command+=(
    --gpus "\"device=$gpu\""
    --ipc=host
    --shm-size=64g
    --ulimit memlock=-1:-1
    -v "$ROOT:/workspace"
    -v "$models:/workspace/models"
    -v "$data:/workspace/data"
    -v "$results:/workspace/results"
    -v "$cache:/root/.cache"
    -e "KVC_TP=$tp"
    -e "CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((tp - 1)))"
)
for name in HF_ENDPOINT KVC_GPU_UTIL KVC_MODEL KVC_SCORER_PATH KVC_KVZAP_PATH KVC_TRI_STATS KVC_GATE_PATH KVC_EVAL_EXTRA_ARGS KVC_PLE VLLM_PLE_CPU_OFFLOAD; do
    if printenv "$name" >/dev/null 2>&1; then
        docker_command+=(-e "$name")
    fi
done
# an explicit VLLM_PLE_CPU_OFFLOAD on the host is honoured by the runners as a forced placement
if printenv VLLM_PLE_CPU_OFFLOAD >/dev/null 2>&1 && ! printenv KVC_PLE >/dev/null 2>&1; then
    if [[ $VLLM_PLE_CPU_OFFLOAD == 1 ]]; then
        docker_command+=(-e "KVC_PLE=cpu")
    else
        docker_command+=(-e "KVC_PLE=gpu")
    fi
fi
docker_command+=("$image:$tag" "${command[@]}")
if ((dry_run)); then
    printf '%q ' "${docker_command[@]}"
    printf '\n'
    exit 0
fi
exec "${docker_command[@]}"
