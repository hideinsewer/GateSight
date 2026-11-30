#!/usr/bin/env python3
import atexit
import argparse
import hashlib
import json
import itertools
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from dataset_fetch import load_scbench
from extra_benchmarks import (
    EXTRA_TASKS, add_extra_arguments, load_extra_examples, prepare_extra_example,
)
from paths import CONFIGS, DATA, MODELS, RESULTS, artifact_state, recorded, save_json
from model_limits import GENERATION_RESERVE, default_max_input, model_max_positions
from scbench_metrics import SCORING_VERSION, score_lenient, score_one, score_summary
from scbench_tasks import (
    TASKS,
    build_scdq_prompts,
    context_text,
    example_context_field,
    max_new_tokens,
    needle_index,
)

assert SCORING_VERSION == "scbench-local-v2"

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_PLUGINS", "qwen38next_kvc")
# Stats are keyed by cfg["stats_key"] (see qwen38next_kvc), so the lookup does
# not depend on vLLM's request-id behaviour.
os.environ.setdefault("KVC_STATS_KEYS", "1")
os.environ.setdefault("KVC_SCORER_PATH", str(CONFIGS / "qwen38_flash_next/block_scorer.npz"))
os.environ.setdefault("KVC_TRI_STATS", str(CONFIGS / "qwen38_flash_next/tri_stats_qwen38next.npz"))
os.environ.setdefault("KVC_GATE_PATH", str(CONFIGS / "qwen38_flash_next/gate_heads_qwen38next.npz"))
os.environ.setdefault("KVC_KVZAP_PATH", str(CONFIGS / "qwen38_flash_next/kvzap_mlp.npz"))

import qwen38next_kvc as kvc_plugin
from qwen38next_kvc.scorer import gate_layer_weights

from kvzip_prompts import (
    KVZIP_CHUNK,
    N_SINK,
    chat_split_texts,
    reconstruction_pairs_ids,
)

MODEL = os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-Flash-Next-FP8"))
GPU_MEMORY_UTILIZATION = float(os.environ.get("KVC_GPU_UTIL", "0.90"))
TENSOR_PARALLEL = int(os.environ.get("KVC_TP", "1"))
VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES", "")
NUM_VISIBLE_DEVICES = len([device for device in VISIBLE_DEVICES.split(",") if device.strip()])
DELIMITER = "[SEPSEPSEP]"
METHODS = {
    "ours": "paper_transfer",
    "ours_flat": "paper_transfer",
    "snapkv": "snapkv",
    "triattention": "triattention",
    "keydiff": "keydiff",
    "kvzap": "kvzap",
    "kvzip": "kvzip",
}


def fork_budget(arm, ours_budget, gate_path) -> dict:
    if arm in ("kvzip", "kvzap"):
        return {"budget": "kvzip_global"}
    if arm == "ours" and ours_budget == "gate":
        return {"budget": "gate", "gate_path": gate_path}
    return {"budget": "flat"}


def chat_prefix(tok):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": DELIMITER}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    prefix, marker, _ = rendered.partition(DELIMITER)
    assert marker
    return prefix


def truncate_input(items, max_length, manner="middle"):
    if max_length < 0 or len(items) <= max_length:
        return items
    if manner == "middle":
        split = max_length // 2
        return items[:split] + items[-split:]
    return None


def context_tokens(tok, context_prompt, prefix, max_input):
    ids = tok(context_prompt, add_special_tokens=False).input_ids
    prefix_ids = tok(prefix, add_special_tokens=False).input_ids
    assert ids[: len(prefix_ids)] == prefix_ids
    truncated = len(ids) > max_input
    if truncated:
        body = truncate_input(ids[len(prefix_ids) :], max_input - len(prefix_ids))
        ids = prefix_ids + body
    if remainder := len(ids) % 4:
        ids = ids[:-remainder]
    assert len(ids) <= max_input and ids[: len(prefix_ids)] == prefix_ids
    return ids, prefix_ids, truncated


def key(context_index, query_index, arm, budget):
    return f"{context_index}:{query_index}:{arm}:{budget}"




_STATS_SEQ = itertools.count()


def generate(llm, prompt_token_ids, max_tokens, kvc):
    from vllm import SamplingParams

    if kvc is not None:
        # Unique, caller-controlled stats key (see qwen38next_kvc._record_stats).
        kvc.setdefault("stats_key", f"stats-{os.getpid()}-{next(_STATS_SEQ)}")
    params = SamplingParams(
        temperature=0.0,
        max_tokens=max_tokens,
        extra_args={"kvc": kvc},
    )
    started = time.perf_counter()
    output = llm.generate(
        [{"prompt_token_ids": prompt_token_ids}], params, use_tqdm=False
    )[0]
    elapsed = time.perf_counter() - started
    return (
        output.outputs[0].text,
        list(map(int, output.outputs[0].token_ids)),
        elapsed,
        kvc_plugin.pop_stats(llm, (kvc or {}).get("stats_key") or output.request_id),
    )


def summarize(rows, task, budgets, arms):
    groups = defaultdict(list)
    contexts = set()
    queries = set()
    for row in rows:
        name = (
            row["arm"]
            if row["arm"] == "no_prune"
            else f'{row["arm"]}@{row["budget"]:g}'
        )
        groups[name].append(row)
        contexts.add(row["context_index"])
        queries.add((row["context_index"], row["query_index"]))
    output = {}
    for name, values in groups.items():
        per_context = defaultdict(list)
        for row in values:
            per_context[row["context_index"]].append(row["score"])
        output[name] = {
            **score_summary(values, task),
            "mean_context_score": statistics.fmean(
                statistics.fmean(x) for x in per_context.values()
            ),
            "mean_seconds": statistics.fmean(x["seconds"] for x in values),
            "mean_probe_wall_seconds": statistics.fmean(
                x.get("probe_wall_seconds", 0.0) for x in values
            ),
            "mean_keep_tokens": statistics.fmean(
                x["mean_keep_tokens"] for x in values if "mean_keep_tokens" in x
            ) if any("mean_keep_tokens" in x for x in values) else None,
            "mean_keep_fraction": statistics.fmean(
                x["mean_keep_fraction"]
                for x in values
                if "mean_keep_fraction" in x
            ) if any("mean_keep_fraction" in x for x in values) else None,
            "n": len(values),
        }
    summary = {
        "n_contexts": len(contexts),
        "n_queries": len(queries),
        "groups": output,
    }
    score_fields = []
    if "no_prune" in arms:
        score = output.get("no_prune", {}).get("mean_score", float("nan"))
        score_fields.append(f"{100 * score:.2f}")
    for arm in (arm for arm in arms if arm != "no_prune"):
        vals = [
            output.get(f"{arm}@{budget:g}", {}).get(
                "mean_score", float("nan")
            )
            for budget in budgets
        ]
        score_fields.append(
            f'{arm} ' + "/".join(f"{100 * value:.2f}" for value in vals)
        )
    seconds = []
    for arm in arms:
        values = [
            group["mean_seconds"]
            for name, group in output.items()
            if name == arm or name.startswith(arm + "@")
        ]
        if values:
            seconds.append(f"{arm}={statistics.fmean(values):.2f}")
    print(
        f'{task} | {summary["n_contexts"]}/{summary["n_queries"]} | '
        + " | ".join(score_fields)
        + " | sec/query "
        + "/".join(seconds),
        flush=True,
    )
    return summary


def parse_context_indices(spec):
    selected = []
    last = -1
    for part in spec.split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", part):
            raise argparse.ArgumentTypeError(f"invalid context range: {part!r}")
        bounds = [int(n) for n in part.split("-")]
        start, end = bounds[0], bounds[-1]
        if start <= last or end < start:
            raise argparse.ArgumentTypeError("context indices must be ascending and distinct")
        selected.append(range(start, end + 1))
        last = end
    return selected


def plugin_digest(plugin_file):
    package = Path(plugin_file).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(p for p in package.rglob("*") if p.is_file()):
        rel = path.relative_to(package)
        if "__pycache__" in rel.parts or path.suffix == ".pyc":
            continue
        digest.update(str(rel).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def resume_config_mismatch(previous, config):
    ignore = {"arms", "budget_rule", "plugin", "scoring_version"}
    missing = "<missing>"
    return {
        key: (previous.get(key, missing), config.get(key, missing))
        for key in sorted((set(previous) | set(config)) - ignore)
        if previous.get(key, missing) != config.get(key, missing)
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted((*TASKS, *EXTRA_TASKS)))
    parser.add_argument("--n-contexts", type=int, default=8)
    parser.add_argument(
        "--budgets", nargs="+", type=float, default=[0.1, 0.2, 0.5]
    )
    parser.add_argument(
        "--arms",
        nargs="+",
        choices=["no_prune", "ours", "ours_flat", "snapkv", "triattention", "kvzap", "kvzip", "keydiff"],
        default=["no_prune", "ours", "snapkv", "triattention", "kvzip", "keydiff"],
        help="ours = the learned token scorer; ours_flat = uniform layer budgets",
    )
    parser.add_argument("--ours-budget", choices=["gate", "flat"], default="gate")
    parser.add_argument("--max-input", type=int, default=None,
                        help="context tokens accepted; default = the model's max_position_embeddings minus 2048")
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--context-indices", type=parse_context_indices)
    parser.add_argument("--seed-from", type=Path)
    add_extra_arguments(parser)
    args = parser.parse_args()
    if args.context_indices is not None and args.n_contexts != 0:
        parser.error("--context-indices requires --n-contexts 0")
    if args.seed_from is not None and args.context_indices is None:
        parser.error("--seed-from requires --context-indices")
    return args


def main():
    args = parse_args()
    assert NUM_VISIBLE_DEVICES == TENSOR_PARALLEL, (
        f"CUDA_VISIBLE_DEVICES must list exactly {TENSOR_PARALLEL} device(s) for "
        f"KVC_TP={TENSOR_PARALLEL}, got {VISIBLE_DEVICES!r}"
    )
    if args.max_input is None:
        args.max_input = default_max_input(MODEL)
    model_limit = model_max_positions(MODEL)
    assert 0 < args.max_input <= model_limit - GENERATION_RESERVE, (
        f"--max-input {args.max_input} must leave {GENERATION_RESERVE} tokens below the model limit {model_limit}"
    )
    print(f"CONTEXT max_input={args.max_input} model_limit={model_limit} max_model_len={args.max_input + GENERATION_RESERVE}", flush=True)
    assert args.n_contexts >= 0
    assert all(0 < budget <= 1 for budget in args.budgets)
    plugin_path = os.path.abspath(kvc_plugin.__file__)
    print(f"KVC_PLUGIN {plugin_path}", flush=True)
    assert Path(plugin_path).resolve().parent.name == "qwen38next_kvc"
    scorer_path = os.environ["KVC_SCORER_PATH"]
    assert Path(scorer_path).is_file(), scorer_path
    tri_stats = os.environ.get("KVC_TRI_STATS")
    if "triattention" in args.arms:
        assert tri_stats and Path(tri_stats).is_file(), tri_stats
    if "kvzap" in args.arms:
        kvzap_path = os.environ["KVC_KVZAP_PATH"]
        assert Path(kvzap_path).is_file(), (
            f"missing KVzap scorer {kvzap_path!r}; train it via training/qwen38_flash_next/train_kvzap.py"
        )
    gate_path = os.environ.get("KVC_GATE_PATH")
    gate_weights = None
    if "ours" in args.arms and args.ours_budget == "gate":
        if not gate_path or not Path(gate_path).is_file():
            raise FileNotFoundError("missing KVC_GATE_PATH")
        gate_weights = gate_layer_weights(gate_path, model=MODEL).tolist()
        print(f"GATE_BUDGET model={MODEL} path={gate_path} layer_weights={gate_weights}", flush=True)
    out = Path(args.out or RESULTS / "qwen38_flash_next" / f"{args.task}.json")
    config = {
        "task": args.task,
        "n_contexts": args.n_contexts,
        "budgets": args.budgets,
        "arms": args.arms,
        "scoring_version": "scbench-local-v2",
        "max_input": args.max_input,
        "model": recorded(MODEL),
        "model_family": "flashnext",
        "tensor_parallel": TENSOR_PARALLEL,
        "artifacts": artifact_state(
            scorer=os.environ["KVC_SCORER_PATH"],
            gate=os.environ["KVC_GATE_PATH"],
            tri_stats=os.environ["KVC_TRI_STATS"],
            **({"kvzap": os.environ["KVC_KVZAP_PATH"]} if "kvzap" in args.arms else {}),
        ),
        "plugin": recorded(plugin_path),
        "plugin_digest": plugin_digest(plugin_path),
        "scorer": recorded(scorer_path),
        "tri_stats": recorded(tri_stats),
        "gate_path": recorded(gate_path) if args.ours_budget == "gate" else None,
        "gate_layer_weights": gate_weights,
        "session_fork": True,
        "budget_rule": {
            "ours": args.ours_budget,
            "ours_flat": "flat",
            "kvzip": "kvzip_global",
            "kvzap": "kvzip_global",
            "others": "flat",
        },
        "kvzip_chunk": KVZIP_CHUNK,
    }
    extra_examples = None
    if args.task in ("gsm8k", "gsm8k_kvzip", "squad", "needle"):
        extra_examples, config["extra_benchmark"] = load_extra_examples(args, DATA)
    source = out if out.exists() else (
        args.seed_from if args.seed_from and args.seed_from.exists() else None
    )
    if source is not None:
        if source == out and not args.resume:
            raise FileExistsError(f"{out} exists; pass --resume")
        payload = json.loads(source.read_text())
        mismatch = resume_config_mismatch(payload["config"], config)
        if mismatch:
            raise ValueError(
                "resume configuration differs for " + ", ".join(mismatch)
                + "; use a new --out or runner --result-name"
            )
        if source != out:
            payload = {
                "config": config,
                "rows": [
                    row for row in payload["rows"]
                    if any(row["context_index"] in span for span in args.context_indices)
                ],
                "summary": {},
            }
    else:
        payload = {"config": config, "rows": [], "summary": {}}
    completed = {
        key(row["context_index"], row["query_index"], row["arm"], row["budget"])
        for row in payload["rows"]
    }
    repo_needles = {}
    if args.task in EXTRA_TASKS:
        examples = extra_examples
    else:
        load_n = (
            0
            if args.task in ("scbench_repoqa", "scbench_repoqa_and_kv")
            else args.n_contexts
        )
        loaded = load_scbench(args.task, load_n)
        repo_needles = needle_index(args.task, loaded)
        examples = loaded if args.n_contexts == 0 else loaded[: args.n_contexts]
    if args.context_indices is not None:
        assert args.context_indices[-1].stop <= len(examples), (
            f"--context-indices out of range for {len(examples)} contexts"
        )
    from vllm import LLM

    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=args.max_input + GENERATION_RESERVE,
        max_num_seqs=1,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        tensor_parallel_size=TENSOR_PARALLEL,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_flashinfer_autotune=False,
        language_model_only=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=0,
    )
    atexit.register(llm.llm_engine.engine_core.shutdown)
    tok = llm.get_tokenizer()
    prefix = chat_prefix(tok)
    _, _, _, kvzip_suffix_ids = chat_split_texts(tok)
    truncated_contexts = {}

    def add_row(
        context_index,
        example,
        query_index,
        query_ids,
        label,
        turn_task,
        score_needles,
        arm,
        budget,
        prediction,
        token_ids,
        seconds,
        stats,
        parent_stats=None,
        fork_stats=None,
        score_seconds=None,
        probe_wall_seconds=0.0,
    ):
        row_key = key(context_index, query_index, arm, budget)
        if row_key in completed:
            return
        row = {
            "context_index": context_index,
            "context_id": example.get("_id", example.get("id", example.get("index"))),
            "query_index": query_index,
            "arm": arm,
            "budget": budget,
            "context_tokens": stats["n"],
            "truncated": truncated_contexts[context_index],
            "query_tokens": len(query_ids),
            "protect": stats["protect_requested"],
            "prediction": prediction,
            "token_ids": token_ids,
            "ground_truth": label,
            "turn_task": turn_task,
            "score": score_one(
                prediction, label, args.task, turn_task, score_needles
            ),
            "score_lenient": score_lenient(
                prediction, label, args.task, turn_task, score_needles
            ),
            "seconds": seconds,
            "mode": stats["session"]["op"],
        }
        if args.task in EXTRA_TASKS:
            row.update(example["metadata"])
        if "first_step_scheduled_tokens" in stats:
            row["first_step_scheduled_tokens"] = stats[
                "first_step_scheduled_tokens"
            ]
        if arm != "no_prune":
            row.update({
                "K": stats["K"],
                "K_layers": stats["K_layers"],
                "score_seconds": score_seconds,
                "probe_wall_seconds": probe_wall_seconds,
                "compact_seconds": fork_stats["gather_seconds"],
                "main_pages_before": parent_stats["main_pages_before"],
                "main_pages_after": stats["main_pages_after"],
                "compressed_pages_before": parent_stats[
                    "compressed_pages_before"
                ],
                "compressed_pages_after": stats["compressed_pages_after"],
                "protect_effective": stats["protect_effective"],
                "via_fork": True,
            })
            row["mean_keep_tokens"] = statistics.fmean(stats["K_layers"])
            row["mean_keep_fraction"] = row["mean_keep_tokens"] / stats["n"]
        payload["rows"].append(row)
        completed.add(row_key)
        payload["summary"] = summarize(
            payload["rows"], args.task, args.budgets, args.arms
        )
        save_json(out, payload)

    for context_index, example in enumerate(examples):
        if (args.context_indices is not None and
                not any(context_index in span for span in args.context_indices)):
            continue
        if args.task in EXTRA_TASKS:
            ctx_ids, query_data, prot = prepare_extra_example(
                example, args.task, tok, args.max_input, block_size=4
            )
            truncated_contexts[context_index] = False
        else:
            prompts, labels, turn_tasks = build_scdq_prompts(
                example, args.task, tok, vt_terse_hint=True
            )
            ctx_ids, prefix_ids, truncated = context_tokens(tok, prompts[0], prefix, args.max_input)
            truncated_contexts[context_index] = truncated
            context = context_text(args.task, example[example_context_field(args.task)])
            assert context, "empty context"
            for candidate in (context, context.lstrip(), context.rstrip(), context.strip()):
                if candidate and prompts[0].endswith(candidate):
                    protected_prompt = prompts[0][: -len(candidate)]
                    break
            else:
                raise AssertionError(
                    (repr(context[:60]), repr(context[-60:]), repr(prompts[0][-60:]))
                )
            prot = min(256, len(tok(protected_prompt, add_special_tokens=False).input_ids))
            query_data = []
            for query, label, turn, turn_task in zip(
                prompts[1:], labels, example["multi_turns"], turn_tasks
            ):
                score_needles = None
                if (turn_task or args.task) == "scbench_repoqa":
                    score_needles = {
                        "name": turn["name"],
                        "lang": example["lang"],
                        "functions": repo_needles[example["repo"]],
                    }
                query_data.append((
                    tok(query, add_special_tokens=False).input_ids,
                    label,
                    turn_task,
                    max_new_tokens(args.task, turn),
                    score_needles,
                ))
        n = len(ctx_ids)
        expected = len(query_data) * (
            int("no_prune" in args.arms)
            + sum(arm != "no_prune" for arm in args.arms) * len(args.budgets)
        )
        if sum(
            row["context_index"] == context_index for row in payload["rows"]
        ) == expected:
            continue
        needed_arms = [
            arm
            for arm in ("ours", "ours_flat", "snapkv", "triattention", "kvzap", "kvzip", "keydiff")
            if arm in args.arms
            and any(
                key(context_index, query_index, arm, budget) not in completed
                for query_index in range(len(query_data))
                for budget in args.budgets
            )
        ]
        parent = f"q38next:{args.task}:{context_index}:parent"
        live = set()
        try:
            first_ids, first_label, first_turn_task, first_max_new, first_needles = query_data[0]
            prediction, token_ids, seconds, parent_stats = generate(
                llm,
                ctx_ids + first_ids,
                first_max_new,
                {
                    "compact_at": n,
                    "p": 1.0,
                    "protect": prot,
                    "method": "identity",
                    "budget": "flat",
                    "session": {"key": parent, "op": "create"},
                    "probe": list(dict.fromkeys(
                        METHODS[arm] for arm in needed_arms if arm != "kvzip"
                    )),
                },
            )
            live.add(parent)
            if "no_prune" in args.arms:
                add_row(
                    context_index,
                    example,
                    0,
                    first_ids,
                    first_label,
                    first_turn_task,
                    first_needles,
                    "no_prune",
                    None,
                    prediction,
                    token_ids,
                    seconds,
                    parent_stats,
                )
                for query_index, (
                    query_ids, label, turn_task, max_new, score_needles
                ) in enumerate(
                    query_data[1:], 1
                ):
                    if (
                        key(context_index, query_index, "no_prune", None)
                        in completed
                    ):
                        continue
                    prediction, token_ids, seconds, stats = generate(
                        llm,
                        ctx_ids + query_ids,
                        max_new,
                        {"session": {"key": parent, "op": "reuse"}},
                    )
                    add_row(
                        context_index,
                        example,
                        query_index,
                        query_ids,
                        label,
                        turn_task,
                        score_needles,
                        "no_prune",
                        None,
                        prediction,
                        token_ids,
                        seconds,
                        stats,
                    )

            kvzip_probe_wall = 0.0
            if "kvzip" in needed_arms:
                target_start = 0
                pairs = reconstruction_pairs_ids(
                    tok, ctx_ids, kvzip_suffix_ids, KVZIP_CHUNK
                )
                for target_ids, _, reconstruction_ids in pairs:
                    target_end = target_start + len(target_ids)
                    _, _, elapsed, _ = generate(
                        llm,
                        ctx_ids + reconstruction_ids,
                        1,
                        {
                            "session": {"key": parent, "op": "reuse"},
                            "probe": {
                                "kvzip": {
                                    "start": target_start,
                                    "end": target_end,
                                    "sink": min(N_SINK, target_start),
                                }
                            },
                        },
                    )
                    kvzip_probe_wall += elapsed
                    target_start = target_end
                assert target_start == n

            for arm in needed_arms:
                method = METHODS[arm]
                score_seconds = kvc_plugin.probe_seconds(llm, parent, method)
                for budget in args.budgets:
                    missing = [
                        query_index
                        for query_index in range(len(query_data))
                        if key(context_index, query_index, arm, budget)
                        not in completed
                    ]
                    if not missing:
                        continue
                    session_key = (
                        f"q38next:{args.task}:{context_index}:{arm}:{budget:g}"
                    )
                    fork_stats = kvc_plugin.fork_session(
                        llm, parent,
                        [{
                            "key": session_key,
                            "p": budget,
                            **fork_budget(arm, args.ours_budget, gate_path),
                            "method": method,
                        }],
                    )[session_key]
                    live.add(session_key)
                    for query_index in missing:
                        query_ids, label, turn_task, max_new, score_needles = query_data[query_index]
                        prediction, token_ids, seconds, stats = generate(
                            llm,
                            ctx_ids + query_ids,
                            max_new,
                            {
                                "session": {
                                    "key": session_key,
                                    "op": "reuse",
                                }
                            },
                        )
                        add_row(
                            context_index,
                            example,
                            query_index,
                            query_ids,
                            label,
                            turn_task,
                            score_needles,
                            arm,
                            budget,
                            prediction,
                            token_ids,
                            seconds,
                            stats,
                            parent_stats,
                            fork_stats,
                            score_seconds,
                            kvzip_probe_wall if arm == "kvzip" else 0.0,
                        )
                    kvc_plugin.release_session(llm, session_key)
                    live.remove(session_key)
            kvc_plugin.release_session(llm, parent)
            live.remove(parent)
        finally:
            for session_key in list(live):
                try:
                    kvc_plugin.release_session(llm, session_key)
                except (KeyError, RuntimeError):
                    # Preserve the original failure if cleanup cannot run.
                    pass
        print(
            f"CONTEXT {context_index + 1}/{len(examples)} "
            f"id={example.get('id', example.get('index'))} "
            f"n={n} prot={prot} full_prefills=1 done",
            flush=True,
        )

    payload["summary"] = summarize(payload["rows"], args.task, args.budgets, args.arms)
    save_json(out, payload)


if __name__ == "__main__":
    main()
