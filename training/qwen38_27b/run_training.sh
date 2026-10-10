#!/usr/bin/env bash
# Train the Qwen3.8-27B estimator: self-rollouts (vLLM) -> GDN signals and rollout LOO utility of every
# attention KV entry (Hugging Face forward) -> max-over-rollout labels -> 64 per-(layer, KV head) MLPs.
# Every stage resumes from its outputs.
#   usage: training/qwen38_27b/run_training.sh [output directory]   (default results/qwen38_27b_training)
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
here=$root/training/qwen38_27b
export KVC_MODEL=${KVC_MODEL:-$root/models/Qwen3.8-27B}
docs=$root/data/corpus/nemotron_docs.json
out=${1:-$root/results/qwen38_27b_training}
[[ -f $docs ]] || { echo "error: $docs missing; build it with training/build_corpus.py" >&2; exit 1; }
mkdir -p "$out"

[[ -s $out/rollouts.jsonl ]] || python "$here/gen_rollouts.py" --docs "$docs" --out "$out/rollouts.jsonl"
python "$here/record_roll_qwen38.py" --docs "$docs" --rollouts "$out/rollouts.jsonl" --out-dir "$out/recordings" --resume
python "$here/build_umax_labels.py" --rec "$out/recordings" --out "$out/labels"
TRAIN_DEVICE=${TRAIN_DEVICE:-cuda} FT_DIR=$out/recordings LABEL_DIR=$out/labels \
    python "$here/scorer_train_mlp.py" --out "$out/recordings/mlp_scorers_umax.npz"
echo "estimator: $out/recordings/mlp_scorers_umax.npz (use it with KVC_SCORER_PATH)"
