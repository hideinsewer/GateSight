#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "usage: run_allocation_ablation.sh [--tasks ...] [--budgets ...] [--n-contexts N (0 = all contexts, default)] [--smoke] [--dry-run]" >&2
    exit 2
}

smoke=0
dry_run=0
n_contexts=0
budgets=(0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1)
tasks=(scbench_kv scbench_qa_eng scbench_many_shot ruler_4096)
while [[ $# -gt 0 ]]; do
    case $1 in
        --smoke) smoke=1; shift ;;
        --dry-run) dry_run=1; shift ;;
        --n-contexts) [[ $# -ge 2 ]] || usage; n_contexts=$2; shift 2 ;;
        --budgets|--tasks)
            option=$1
            shift
            values=()
            while [[ $# -gt 0 && $1 != --* ]]; do values+=("$1"); shift; done
            ((${#values[@]})) || usage
            if [[ $option == --budgets ]]; then budgets=("${values[@]}"); else tasks=("${values[@]}"); fi ;;
        *) usage ;;
    esac
done

[[ $n_contexts =~ ^[0-9]+$ ]] || usage
for task in "${tasks[@]}"; do
    case $task in
        scbench_kv|scbench_qa_eng|scbench_many_shot|ruler_4096) ;;
        *) echo "error: unsupported task: $task" >&2; exit 2 ;;
    esac
done
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export KVC_MODEL=${KVC_MODEL:-$workspace/models/Qwen3.8-27B}
out_dir=${KVC_RESULTS:-$workspace/results}/qwen38_27b_ablation
if ((smoke)); then
    n_contexts=2
    budgets=(0.9 0.1)
    out_dir=$out_dir/smoke
fi
ruler_count=$n_contexts
if ((ruler_count == 0)); then ruler_count=100; fi
if ((dry_run)); then
    echo "dry run: tasks=${tasks[*]} budgets=${budgets[*]} n_contexts=$n_contexts ruler_per_task=$ruler_count results=$out_dir"
    exit 0
fi
mkdir -p "$out_dir"

for task in "${tasks[@]}"; do
    json=$out_dir/$task.json
    log=$out_dir/$task.log
    echo "[$(date -u +%FT%TZ)] 27b allocation $task" | tee -a "$log"
    if [[ $task == ruler_4096 ]]; then
        evaluator=$workspace/evaluation/ruler_eval_vllm.py
        task_args=(--tasks cwe niah_multiquery niah_multivalue niah_single_3 --per-task "$ruler_count" --arms ours ours_flat ours_pyramid ours_adakv)
    else
        evaluator=$workspace/evaluation/scbench_eval.py
        task_args=(--task "$task" --n-contexts "$n_contexts" --methods ours ours_flat ours_pyramid ours_adakv)
    fi
    python "$evaluator" "${task_args[@]}" --budgets "${budgets[@]}" --out "$json" --resume 2>&1 | tee -a "$log"
done

echo "ALLOCATION_ABLATION done"
python "$workspace/scripts/summarize_main_results.py" "$out_dir" --csv "$out_dir/data_main_results.csv" --markdown "$out_dir/summary.md"
