#!/usr/bin/env python3
"""Summarize SCBench and RULER evaluator results."""

import argparse
import csv
import io
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

SCBENCH_TASKS = (
    "scbench_kv", "scbench_prefix_suffix", "scbench_vt", "scbench_repoqa",
    "scbench_qa_eng", "scbench_qa_chn", "scbench_choice_eng",
    "scbench_many_shot", "scbench_summary", "scbench_mf",
    "scbench_summary_with_needles", "scbench_repoqa_and_kv",
)
MIXED_SUBTASKS = {
    "scbench_summary_with_needles": ("scbench_summary", "scbench_passkey"),
    "scbench_repoqa_and_kv": ("scbench_repoqa", "scbench_kv"),
}
METHOD_NAMES = {"ours_flat": "ours-flat", "ours_pyramid": "ours-pyramid"}
METHOD_ORDER = {
    name: index for index, name in enumerate(
        ("no_prune", "ours", "ours-flat", "ours-pyramid", "snapkv", "kvzip", "triattention", "keydiff")
    )
}
MODEL_NAMES = {"27b": "Qwen3.8-27B", "flashnext": "Qwen3.8-Flash-Next"}


def collect_files(arguments):
    files = []
    for argument in arguments:
        path = Path(argument)
        if path.is_dir():
            files.extend(sorted(path.glob("*.json")))
        elif path.is_file():
            files.append(path)
        else:
            raise SystemExit(f"input not found: {path}")
    return list(dict.fromkeys(path.resolve() for path in files))


def load_results(arguments):
    results = {}
    for path in collect_files(arguments):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
            continue
        config = payload["config"]
        if isinstance(payload.get("items"), dict):
            task = "ruler_4096"
            rows = []
            for item in payload["items"].values():
                for method, runs in item["runs"].items():
                    if method == "no_prune":
                        rows.append({"method": method, "budget": 1.0, "score": runs["score"], "ruler_task": item["task"]})
                    else:
                        rows.extend(
                            {"method": method, "budget": float(p), "score": run["score"], "ruler_task": item["task"]}
                            for p, run in runs.items()
                        )
        elif isinstance(payload.get("rows"), list):
            task = config.get("task")
            rows = payload["rows"]
        else:
            continue
        if task not in (*SCBENCH_TASKS, "ruler_4096"):
            raise SystemExit(f"unknown task in {path}: {task!r}")
        model = config.get("model_family")
        if model is None:
            # Legacy results have no model_family; use their evaluator schema when possible.
            checkpoint = str(config.get("model", ""))
            if config.get("task") == "ruler" or (rows and "arm" in rows[0]) or "Flash-Next" in checkpoint:
                model = "flashnext"
            elif "Qwen3.8-27B" in checkpoint or (task != "ruler_4096" and rows and "method" in rows[0]):
                model = "27b"
        if model not in MODEL_NAMES:
            raise SystemExit(f"missing or unknown model_family in {path}; identify the checkpoint as 27b or flashnext")
        key = model, task
        if key in results:
            raise SystemExit(f"duplicate result for {model}/{task}: {results[key][0]} and {path}")
        results[key] = path, rows
    if not results:
        raise SystemExit("no evaluator JSON files found")
    return results


def result_groups(results):
    groups = {}
    for (model, task), (_, rows) in results.items():
        grouped = defaultdict(list)
        for row in rows:
            method = METHOD_NAMES.get(row.get("arm", row.get("method")), row.get("arm", row.get("method")))
            budget = 1.0 if method == "no_prune" else float(row["budget"])
            grouped[method, budget].append(row)
        groups[model, task] = grouped
    return groups


def group_sort(item):
    method, budget = item
    return METHOD_ORDER.get(method, len(METHOD_ORDER)), -budget, method


def subtask_means(task, values):
    grouped = defaultdict(list)
    for row in values:
        if row.get("turn_task") is not None:
            grouped[row["turn_task"]].append(row["score"])
    return {
        subtask: (statistics.fmean(grouped[subtask]), len(grouped[subtask]))
        for subtask in MIXED_SUBTASKS.get(task, ()) if grouped[subtask]
    }


def task_score(task, values):
    subtasks = subtask_means(task, values)
    return (
        statistics.fmean(score for score, _ in subtasks.values())
        if subtasks else statistics.fmean(row["score"] for row in values)
    )


def p_label(p):
    return "1.0" if p == 1.0 else f"{p:g}"


def make_csv(groups):
    rows = []
    for model in MODEL_NAMES:
        scbench = [(task, groups[model, task]) for task in SCBENCH_TASKS if (model, task) in groups]
        if scbench:
            common = set.intersection(*(set(group) for _, group in scbench))
            for method, p in common:
                score = statistics.fmean(task_score(task, group[method, p]) for task, group in scbench)
                rows.append((f"scbench_{model}", method, p, 100 * score))
        for (method, p), values in groups.get((model, "ruler_4096"), {}).items():
            rows.append((f"ruler_4096_{model}", method, p, 100 * statistics.fmean(row["score"] for row in values)))
    rows.sort(key=lambda row: (row[0], group_sort((row[1], row[2]))))
    output = io.StringIO(newline="")
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("benchmark", "method", "p", "accuracy"))
    for benchmark, method, p, accuracy in rows:
        writer.writerow((benchmark, method, p_label(p), f"{accuracy:.6f}"))
    return output.getvalue()


def markdown_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines.extend("| " + " | ".join(map(str, row)) + " |" for row in rows)
    return "\n".join(lines)


def make_markdown(groups):
    lines = ["# Main results", ""]
    for model, title in MODEL_NAMES.items():
        lines.extend((f"## {title}", ""))
        scbench_rows = []
        for task in SCBENCH_TASKS:
            for method_p, values in sorted(groups.get((model, task), {}).items(), key=lambda item: group_sort(item[0])):
                method, p = method_p
                scbench_rows.append((task, method, p_label(p), f"{100 * task_score(task, values):.2f}", len(values)))
                scbench_rows.extend(
                    (f"{task} / {subtask}", method, p_label(p), f"{100 * score:.2f}", count)
                    for subtask, (score, count) in subtask_means(task, values).items()
                )
        if scbench_rows:
            lines.extend(("### SCBench", "", markdown_table(("task", "method", "p", "accuracy (%)", "n"), scbench_rows), ""))
        ruler_rows = []
        for method_p, values in sorted(groups.get((model, "ruler_4096"), {}).items(), key=lambda item: group_sort(item[0])):
            method, p = method_p
            by_task = defaultdict(list)
            for row in values:
                by_task[row["ruler_task"]].append(row["score"])
            ruler_rows.extend(
                (task, method, p_label(p), f"{100 * statistics.fmean(scores):.2f}", len(scores))
                for task, scores in sorted(by_task.items())
            )
        if ruler_rows:
            lines.extend(("### RULER-4096", "", markdown_table(("task", "method", "p", "accuracy (%)", "n"), ruler_rows), ""))
    return "\n".join(lines).rstrip() + "\n"


def write_or_print(content, destination, label):
    if destination is None:
        print(content, end="")
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(content, encoding="utf-8")
        print(f"wrote {label}: {destination}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    groups = result_groups(load_results(args.inputs))
    write_or_print(make_csv(groups), args.csv, "CSV")
    if args.csv is None and args.markdown is None:
        print()
    write_or_print(make_markdown(groups), args.markdown, "Markdown")


if __name__ == "__main__":
    main()
