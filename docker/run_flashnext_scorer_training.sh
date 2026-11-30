#!/usr/bin/env bash
# Retrain the Flash-Next sparse-LOO token scorer and gate table on a checkpoint.
# Every stage resumes from its outputs. Needs the training corpus (training/build_corpus.py).
set -euo pipefail

usage() {
    echo "usage: run_flashnext_scorer_training.sh [--model PATH] [--limit N] [--smoke] [--tri-stats] [--out DIR] [--dry-run]" >&2
    exit 2
}

model=
limit=0
smoke=0
tri_stats=0
out=
dry_run=0
while [[ $# -gt 0 ]]; do
    case $1 in
        --model|--limit|--out)
            [[ $# -ge 2 ]] || usage
            case $1 in
                --model) model=$2 ;;
                --limit) limit=$2 ;;
                --out) out=$2 ;;
            esac
            shift 2
            ;;
        --smoke) smoke=1; shift ;;
        --tri-stats) tri_stats=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        *) usage ;;
    esac
done
[[ $limit =~ ^[0-9]+$ ]] || usage

workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
if [[ -n $model ]]; then
    export KVC_MODEL=$model
fi
export KVC_MODEL=${KVC_MODEL:-$workspace/models/Qwen3.8-Flash-Next-FP8}
# PLE tables on the GPU or in the CPU worker, decided from the card and the checkpoint (KVC_PLE=auto|gpu|cpu)
source "$(dirname "${BASH_SOURCE[0]}")/ple_placement.sh"
if ((dry_run)) && [[ ${KVC_PLE:-auto} == auto ]]; then
    echo "PLE placement: decided at run time (dry run)"
else
    kvc_ple_placement
fi
out=${out:-${KVC_RESULTS:-$workspace/results}/qwen38_flash_next_training}
tri_tokens=32768
if ((smoke)); then
    limit=8
    out=$out/smoke
    tri_tokens=4096
fi

training=$workspace/training/qwen38_flash_next
docs=$workspace/data/corpus/nemotron_docs.json
[[ -f $docs ]] || { echo "error: $docs missing; build it with training/build_corpus.py" >&2; exit 1; }
rollouts=$out/rollouts
records=$out/records_sparse_loo
scorer=$out/block_scorer.npz
gate_out=$out/gate_heads_qwen38next.npz
tri_out=$out/tri_stats_qwen38next.npz
gpu_util=${KVC_GPU_UTIL:-0.95}
sampling=(--max-ctx 2048 --m 4 --min-tokens 8 --max-tokens 128 --seed 0)
limit_args=()
if ((limit)); then
    limit_args=(--limit "$limit")
fi

run() {
    echo "+ $*"
    ((dry_run)) || "$@"
}

if ((!dry_run)); then
    mkdir -p "$out"
    exec > >(tee -a "$out/scorer_training.log") 2>&1
fi
echo "[$(date -u +%FT%TZ)] scorer training KVC_MODEL=$KVC_MODEL limit=$limit out=$out"

# 1. self-rollouts without the plugin (CUDA graphs)
run env VLLM_PLUGINS= python "$training/generate_rollouts.py" \
    --model "$KVC_MODEL" --docs "$docs" --out-dir "$rollouts" \
    "${sampling[@]}" --gpu-util "$gpu_util" ${limit_args[@]+"${limit_args[@]}"} --resume
# 2. replay under the plugin: GDN signals + ungated token LOO on actual QSA support
run env VLLM_PLUGINS=qwen38next_kvc python "$training/record_qsa.py" \
    --model "$KVC_MODEL" --docs "$docs" --out-dir "$records" --rollouts-dir "$rollouts" \
    "${sampling[@]}" --gpu-util "$gpu_util" ${limit_args[@]+"${limit_args[@]}"} --resume
# 3. per-(layer, KV head) token MLPs (the same document limit, in corpus order)
run env VLLM_PLUGINS= python "$training/train_block_scorer.py" \
    --data "$records" --out "$scorer" ${limit_args[@]+"${limit_args[@]}"}
if ((!dry_run)); then
    python - "$scorer" <<'PY'
import json, sys
import numpy as np
with np.load(sys.argv[1]) as source:
    meta = json.loads(str(source["meta_json"]))
assert meta.get("kind") == "sparse_loo_token" and not meta.get("uses_age_feats", False), meta
PY
fi
# 4. token-weighted output gates for per-layer block budgets
run python "$training/gate_table.py" \
    --records "$records" --out "$gate_out" --model "$KVC_MODEL" ${limit_args[@]+"${limit_args[@]}"}
# 5. optional: TriAttention per-head statistics on the same checkpoint (first tokens of the rollout contexts)
if ((tri_stats)); then
    if [[ -f $tri_out ]]; then
        echo "TriAttention statistics already exist: $tri_out"
    else
        if ((!dry_run)); then
            available=$(python - "$rollouts" "$limit" <<'PY'
import json, sys
from pathlib import Path
paths = sorted(Path(sys.argv[1]).glob("doc_*.json"))
limit = int(sys.argv[2])
if limit:
    paths = paths[:limit]
print(sum(len(json.loads(path.read_text())["context_ids"]) for path in paths))
PY
)
            if ((available < tri_tokens)); then
                tri_tokens=$((available / 4 * 4))
                echo "WARNING: the selected rollouts hold only $available context tokens; TriAttention statistics use $tri_tokens tokens instead of the protocol's 32,768"
            fi
            ((tri_tokens > 0)) || { echo "error: no rollout context tokens to calibrate on" >&2; exit 1; }
        fi
        run env VLLM_PLUGINS=qwen38next_kvc python "$workspace/evaluation/tri_calibrate_qwen38next.py" \
            --input-dir "$rollouts" --tokens "$tri_tokens" --out "$tri_out"
    fi
fi
echo "SCORER_TRAINING done scorer=$scorer gate=$gate_out"
