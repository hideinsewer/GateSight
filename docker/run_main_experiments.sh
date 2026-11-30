#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "usage: run_main_experiments.sh <27b|flashnext> [--model PATH] [--result-name NAME] [--smoke] [--kvzap] [--n-contexts N] [--max-input N] [--budgets ...] [--tasks ...] [--dry-run]" >&2
    echo "  opt-in extra tasks: squad gsm8k_kvzip gsm8k needle (--squad-file PATH --squad-max-new-tokens N --gsm8k-file PATH --gsm8k-max-new-tokens N --gsm8k-min-context-tokens N --needle-lengths ... --needle-depths ... --needle-repeats N --needle-seed N --needle-haystack PATH)" >&2
    exit 2
}

[[ $# -ge 1 ]] || usage
model=$1
shift
[[ $model == 27b || $model == flashnext ]] || usage

smoke=0
with_kvzap=0
result_name_override=
model_path=
dry_run=0
workspace=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
results_root=${KVC_RESULTS:-$workspace/results}
n_contexts=
max_input=
gsm8k_args=()
squad_args=()
needle_args=()
needle_grid_explicit=0
budgets=(0.9 0.8 0.7 0.6 0.5 0.4 0.3 0.2 0.1)
tasks=(scbench_kv scbench_prefix_suffix scbench_vt scbench_repoqa scbench_qa_eng scbench_qa_chn scbench_choice_eng scbench_many_shot scbench_summary scbench_mf scbench_summary_with_needles scbench_repoqa_and_kv ruler_4096)
while [[ $# -gt 0 ]]; do
    case $1 in
        --smoke) smoke=1; shift ;;
        --kvzap) with_kvzap=1; shift ;;
        --n-contexts|--max-input|--result-name|--model|--gsm8k-file|--gsm8k-max-new-tokens|--gsm8k-min-context-tokens|--squad-file|--squad-max-new-tokens|--needle-repeats|--needle-seed|--needle-haystack)
            [[ $# -ge 2 ]] || usage
            case $1 in
                --n-contexts) n_contexts=$2 ;;
                --max-input) max_input=$2 ;;
                --result-name) result_name_override=$2 ;;
                --model) model_path=$2 ;;
                --gsm8k-*) gsm8k_args+=("$1" "$2") ;;
                --squad-*) squad_args+=("$1" "$2") ;;
                --needle-repeats) needle_args+=("$1" "$2"); needle_grid_explicit=1 ;;
                --needle-*) needle_args+=("$1" "$2") ;;
            esac
            shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --budgets|--tasks|--needle-lengths|--needle-depths)
            option=$1
            shift
            values=()
            while [[ $# -gt 0 && $1 != --* ]]; do
                values+=("$1")
                shift
            done
            ((${#values[@]})) || usage
            case $option in
                --budgets) budgets=("${values[@]}") ;;
                --tasks) tasks=("${values[@]}") ;;
                *) needle_args+=("$option" "${values[@]}"); needle_grid_explicit=1 ;;
            esac ;;
        *) usage ;;
    esac
done

[[ -z $n_contexts || $n_contexts =~ ^[0-9]+$ ]] || usage
[[ -z $max_input || $max_input =~ ^[1-9][0-9]*$ ]] || usage
for task in "${tasks[@]}"; do
    case $task in
        ruler_4096|squad|gsm8k|gsm8k_kvzip|needle|scbench_kv|scbench_prefix_suffix|scbench_vt|scbench_repoqa|scbench_qa_eng|scbench_qa_chn|scbench_choice_eng|scbench_many_shot|scbench_summary|scbench_mf|scbench_summary_with_needles|scbench_repoqa_and_kv) ;;
        *) echo "error: unsupported task: $task" >&2; exit 2 ;;
    esac
done
if ((smoke)); then
    n_contexts=2
    budgets=(0.9 0.1)
    if ((!needle_grid_explicit)); then
        needle_args+=(--needle-lengths 4096 --needle-depths 0 100 --needle-repeats 1)
    fi
fi

if [[ $model == 27b ]]; then default_name=qwen38_27b; else default_name=qwen38_flash_next; fi
result_name=${result_name_override:-$default_name}
[[ $result_name =~ ^[A-Za-z0-9._-]+$ ]] || usage
if [[ -n $model_path ]]; then export KVC_MODEL=$model_path; fi
if [[ $model == 27b ]]; then
    export KVC_MODEL=${KVC_MODEL:-$workspace/models/Qwen3.8-27B}
    scbench_evaluator=$workspace/evaluation/scbench_eval.py
    ruler_evaluator=$workspace/evaluation/ruler_eval_vllm.py
    methods=(ours snapkv triattention kvzip keydiff)
    if ((with_kvzap)); then methods+=(kvzap); fi
    selector=(--methods "${methods[@]}")
    ruler_selector=(--arms "${methods[@]}")
else
    export KVC_MODEL=${KVC_MODEL:-$workspace/models/Qwen3.8-Flash-Next-FP8}
    scbench_evaluator=$workspace/evaluation/scbench_eval_qwen38next_session.py
    ruler_evaluator=$workspace/evaluation/ruler_eval_qwen38next_session.py
    arms=(no_prune ours snapkv triattention kvzip keydiff)
    if ((with_kvzap)); then arms+=(kvzap); fi
    selector=(--arms "${arms[@]}" --ours-budget gate)
    ruler_selector=(--arms "${arms[@]}" --ours-budget gate)
fi

out_dir=$results_root/$result_name
if ((smoke)); then out_dir=$out_dir/smoke; fi
ruler_count=${n_contexts:-100}
if ((ruler_count == 0)); then ruler_count=100; fi
eval_extra_args=()
if [[ -n ${KVC_EVAL_EXTRA_ARGS:-} ]]; then read -r -a eval_extra_args <<< "$KVC_EVAL_EXTRA_ARGS"; fi
if ((dry_run)); then
    echo "dry run: model=$model KVC_MODEL=$KVC_MODEL KVC_TP=${KVC_TP:-1} results=$out_dir tasks=${tasks[*]} budgets=${budgets[*]} max_input=${max_input:-model-default}"
    for task in "${tasks[@]}"; do
        if [[ $task == ruler_4096 ]]; then echo "evaluator=$ruler_evaluator task=$task per_task=$ruler_count"; else echo "evaluator=$scbench_evaluator task=$task n_contexts=${n_contexts:-0}"; fi
    done
    exit 0
fi
mkdir -p "$out_dir"

for task in "${tasks[@]}"; do
    json=$out_dir/$task.json
    log=$out_dir/$task.log
    if [[ $task == ruler_4096 ]]; then
        evaluator=$ruler_evaluator
        task_args=(--per-task "$ruler_count" "${ruler_selector[@]}")
    else
        evaluator=$scbench_evaluator
        task_args=(--task "$task" --n-contexts "${n_contexts:-0}" "${selector[@]}")
        [[ -z $max_input ]] || task_args+=(--max-input "$max_input")
        case $task in
            gsm8k|gsm8k_kvzip) if ((${#gsm8k_args[@]})); then task_args+=("${gsm8k_args[@]}"); fi ;;
            squad) if ((${#squad_args[@]})); then task_args+=("${squad_args[@]}"); fi ;;
            needle) if ((${#needle_args[@]})); then task_args+=("${needle_args[@]}"); fi ;;
        esac
        task_args+=(${eval_extra_args[@]+"${eval_extra_args[@]}"})
    fi
    echo "[$(date -u +%FT%TZ)] $model $task KVC_MODEL=$KVC_MODEL KVC_TP=${KVC_TP:-1}" | tee -a "$log"
    set +e
    python "$evaluator" "${task_args[@]}" --budgets "${budgets[@]}" --out "$json" --resume 2>&1 | tee -a "$log"
    rc=${PIPESTATUS[0]}
    set -e
    if ((rc != 0)); then
        echo "MAIN_EXPERIMENTS FAILED task=$task rc=$rc" | tee -a "$log" >&2
        exit "$rc"
    fi
done

echo "MAIN_EXPERIMENTS done"
summary_args=(--csv "$out_dir/data_main_results.csv" --markdown "$out_dir/summary.md")
if [[ -f $out_dir/needle.json ]]; then summary_args+=(--needle-csv "$out_dir/needle_grid.csv"); fi
python "$workspace/scripts/summarize_main_results.py" "$out_dir" "${summary_args[@]}"
