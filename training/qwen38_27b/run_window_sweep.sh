#!/usr/bin/env bash
# Estimator window ablation (Qwen3.8-27B): retrain the estimator reading 3, 9 or 12 preceding GDN layers
# (6 is the shipped estimator) on the recordings and labels of run_training.sh; the runs go concurrently.
# Each writes mlp_scorers_umax_w<W>.npz and its LOSO report mlp_train_report_umax_w<W>.json.
#   usage: training/qwen38_27b/run_window_sweep.sh [training output directory] ["3 9 12"]
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
out=${1:-$root/results/qwen38_27b_training}
export TRAIN_DEVICE=${TRAIN_DEVICE:-cuda} FT_DIR=$out/recordings LABEL_DIR=$out/labels
pids=()
for w in ${2:-3 9 12}; do
    WINDOW=$w python "$root/training/qwen38_27b/scorer_train_mlp.py" --out "$FT_DIR/mlp_scorers_umax_w$w.npz" \
        > "$FT_DIR/train_umax_w$w.log" 2>&1 &
    pids+=($!)
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=$?
done
exit "$status"
