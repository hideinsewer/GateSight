#!/usr/bin/env python3
import argparse
import json
import itertools
import os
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
# vLLM 0.28.0 input_processor.py:236-253 otherwise adds an internal suffix,
# while RequestOutput retains the external ID (output_processor.py:377).
# LLM.generate supplies unique increasing IDs in this serial evaluator.
# Stats are keyed by cfg["stats_key"] (see kvc_plugin), so vLLM's request-id
# randomisation is irrelevant — no deprecated VLLM_DISABLE_REQUEST_ID_RANDOMIZATION.
os.environ.setdefault("KVC_STATS_KEYS", "1")

os.environ.setdefault("KVC_SCORER_PATH", str(CONFIGS / "qwen38_27b/mlp_scorers_umax.npz"))
os.environ.setdefault("KVC_GATE_PATH", str(CONFIGS / "qwen38_27b/gate_heads.json"))
os.environ.setdefault("KVC_TRI_STATS", str(CONFIGS / "qwen38_27b/tri_stats.npz"))
os.environ.setdefault("KVC_KVZAP_PATH", str(CONFIGS / "qwen38_27b/kvzap_mlp.npz"))

import sys
if sys.path and os.path.abspath(sys.path[0]) == os.path.dirname(os.path.abspath(__file__)):
    sys.path.pop(0)

import torch

import kvc_plugin
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vllm import LLM, SamplingParams

from kvzip_prompts import KVZIP_CHUNK, N_SINK, chat_split_texts, reconstruction_pairs_ids
MODEL = os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-27B"))
DELIMITER = "[SEPSEPSEP]"
GPU_MEMORY_UTILIZATION = float(os.environ.get("KVC_GPU_UTIL", "0.90"))
TENSOR_PARALLEL = int(os.environ.get("KVC_TP", "1"))
VISIBLE_DEVICES = os.environ.get("CUDA_VISIBLE_DEVICES", "")
NUM_VISIBLE_DEVICES = len([device for device in VISIBLE_DEVICES.split(",") if device.strip()])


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
    assert len(ids) <= max_input and ids[: len(prefix_ids)] == prefix_ids
    return ids, prefix_ids, truncated


def key(context_index, query_index, arm, budget):
    return f"{context_index}:{query_index}:{arm}:{budget}"




def manager_for(llm):
    engine = llm.llm_engine
    candidates = [
        getattr(engine, "engine_core", None),
        getattr(engine, "engine_core_client", None),
    ]
    for candidate in list(candidates):
        if candidate is not None:
            candidates.extend(
                [getattr(candidate, "engine_core", None), getattr(candidate, "core", None)]
            )
    return next(
        candidate.scheduler.kv_cache_manager
        for candidate in candidates
        if candidate is not None
        and getattr(candidate, "scheduler", None) is not None
        and getattr(candidate.scheduler, "kv_cache_manager", None) is not None
    )


_SEEN_REQUEST_IDS: set[str] = set()


_STATS_SEQ = itertools.count()


def generate(llm, prompt, max_new, cfg=None):
    if cfg is not None:
        # Unique, caller-controlled stats key: the plugin records worker stats under
        # it, so pop_stats() no longer depends on vLLM's request-id behaviour.
        cfg.setdefault("stats_key", f"stats-{os.getpid()}-{next(_STATS_SEQ)}")
    extra = {"kvc": cfg} if cfg is not None else None
    params = SamplingParams(temperature=0.0, max_tokens=max_new, extra_args=extra)
    started = time.perf_counter()
    request_output = llm.generate(
        [{"prompt_token_ids": prompt}], params, use_tqdm=False
    )[0]
    seconds = time.perf_counter() - started
    output = request_output.outputs[0]
    stats = None
    if cfg is not None:
        request_id = request_output.request_id
        # vLLM warns that duplicate externally-provided request ids can cause
        # "subtle correctness errors" with randomisation disabled (which the plugin
        # needs). Make any collision loud instead of silent.
        if request_id in _SEEN_REQUEST_IDS:
            raise RuntimeError(f"duplicate request id {request_id!r}: ids must be unique per engine")
        _SEEN_REQUEST_IDS.add(request_id)
        stats = kvc_plugin.pop_stats(llm, cfg.get("stats_key") or request_id)
    return output.text, list(map(int, output.token_ids)), seconds, stats


def summarize(rows, task):
    groups = defaultdict(list)
    for row in rows:
        name = row["method"] if row["method"] == "no_prune" else f'{row["method"]}@{row["budget"]:g}'
        groups[name].append(row)
    output = {}
    for name, values in groups.items():
        output[name] = {
            **score_summary(values, task),
            "mean_seconds": statistics.fmean(row["seconds"] for row in values),
            "mean_score_seconds": statistics.fmean(row["score_seconds"] for row in values),
            "mean_probe_wall_seconds": statistics.fmean(row["probe_wall_seconds"] for row in values),
            "n": len(values),
        }
    print(f"{task} | " + " | ".join(f"{name}={100 * value['mean_score']:.2f}" for name, value in sorted(output.items())), flush=True)
    return {"groups": output}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=sorted((*TASKS, *EXTRA_TASKS)))
    parser.add_argument("--n-contexts", type=int, default=8)
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.1, 0.2, 0.5])
    parser.add_argument("--methods", nargs="+",
                        choices=("ours", "ours_flat", "ours_pyramid", "ours_adakv", "snapkv", "kvzip", "kvzap", "triattention", "keydiff"),
                        default=["ours", "snapkv", "triattention", "kvzip", "keydiff"],
                        help="ours uses gate-proportional layer budgets; ours_flat, ours_pyramid and ours_adakv use flat, PyramidKV and Ada-KV budgets")
    parser.add_argument("--max-input", type=int, default=None,
                        help="context tokens accepted; default = the model's max_position_embeddings minus 2048")
    parser.add_argument("--out")
    parser.add_argument("--resume", action="store_true")
    add_extra_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    assert TENSOR_PARALLEL in (1, 2, 4), "KVC_TP must be 1, 2 or 4; KV-head replication is unsupported"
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
    assert len(set(args.methods)) == len(args.methods)
    plugin_path = os.path.abspath(kvc_plugin.__file__)
    print(f"KVC_PLUGIN {plugin_path}", flush=True)
    assert Path(plugin_path).resolve().parent.name == "kvc_plugin"
    if "kvzap" in args.methods:
        kvzap_path = os.environ["KVC_KVZAP_PATH"]
        assert Path(kvzap_path).is_file(), (
            f"missing KVzap scorer {kvzap_path!r}; train it via training/qwen38_27b/train_kvzap.py"
        )
    out = Path(args.out or RESULTS / "qwen38_27b" / f"{args.task}.json")
    config = {
        "task": args.task,
        "n_contexts": args.n_contexts,
        "budgets": args.budgets,
        "methods": args.methods,
        "scoring_version": "scbench-local-v2",
        "max_input": args.max_input,
        "model": recorded(MODEL),
        "model_family": "27b",
        "tensor_parallel": TENSOR_PARALLEL,
        "artifacts": artifact_state(
            scorer=os.environ["KVC_SCORER_PATH"],
            gate=os.environ["KVC_GATE_PATH"],
            tri_stats=os.environ["KVC_TRI_STATS"],
            **({"kvzap": os.environ["KVC_KVZAP_PATH"]} if "kvzap" in args.methods else {}),
        ),
        "budget_rule": {
            "ours": "lpow1.0",
            "kvzip": "kvzip_global",
            "kvzap": "kvzip_global",
            "others": "flat",
            "ours_flat": "flat",
            "ours_pyramid": "pyramid",
            "ours_adakv": "adakv",
        },
        "session": True,
        "fork": True,
    }
    extra_examples = None
    if args.task in ("gsm8k", "gsm8k_kvzip", "squad", "needle"):
        extra_examples, config["extra_benchmark"] = load_extra_examples(args, DATA)
    if out.exists():
        if not args.resume:
            raise FileExistsError(f"{out} exists; pass --resume")
        payload = json.loads(out.read_text())
        ignore = ("methods", "budget_rule", "scoring_version")
        stored = {k: v for k, v in payload["config"].items() if k not in ignore}
        mine = {k: v for k, v in config.items() if k not in ignore}
        if stored != mine:
            raise ValueError("resume configuration differs; use a new --out or runner --result-name")
        payload["config"] = config
    else:
        payload = {"config": config, "rows": [], "summary": {}}
    completed = {
        key(row["context_index"], row["query_index"], row["method"], row["budget"])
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
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=args.max_input + GENERATION_RESERVE,
        max_num_seqs=1,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        tensor_parallel_size=TENSOR_PARALLEL,
        distributed_executor_backend="mp" if TENSOR_PARALLEL > 1 else "uni",
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=0,
    )
    free_bytes, _ = torch.cuda.mem_get_info()
    print(f"ENGINE gpu_memory_utilization={GPU_MEMORY_UTILIZATION} free_bytes={free_bytes} free_gib={free_bytes / 2**30:.3f}", flush=True)
    if free_bytes < 6 * 2**30:
        print(f"WARNING free GPU memory after engine start is {free_bytes / 2**30:.1f} GiB (< 6 GiB); probe buffers may run out of memory", flush=True)
    manager = manager_for(llm)
    tok = llm.get_tokenizer()
    prefix = chat_prefix(tok)
    prefix_ids = tok(prefix, add_special_tokens=False).input_ids
    _, _, _, suffix_ids = chat_split_texts(tok)

    prepared = []
    truncated_contexts = {}
    for example in examples:
        if args.task in EXTRA_TASKS:
            ctx_ids, query_data, prot = prepare_extra_example(
                example, args.task, tok, args.max_input, block_size=1
            )
            truncated_contexts[len(prepared)] = False
            prepared.append((example, ctx_ids, query_data, prot))
            continue
        prompts, labels, turn_tasks = build_scdq_prompts(example, args.task, tok)
        ctx_ids, checked_prefix_ids, truncated = context_tokens(
            tok,
            prompts[0],
            prefix,
            args.max_input,
        )
        assert checked_prefix_ids == prefix_ids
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
        prot = min(
            256,
            len(tok(protected_prompt, add_special_tokens=False).input_ids),
        )
        query_data = []
        for prompt, label, turn, turn_task in zip(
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
                tok(prompt, add_special_tokens=False).input_ids,
                label,
                turn_task,
                max_new_tokens(args.task, turn),
                score_needles,
            ))
        truncated_contexts[len(prepared)] = truncated
        prepared.append((example, ctx_ids, query_data, prot))

    def add_row(context_index, example, query_index, query_ids, label, turn_task,
                score_needles, method, budget,
                prediction, token_ids, seconds, stats, score_seconds, probe_wall_seconds,
                via_fork, primary_prediction=None, gather_seconds=None):
        row_key = key(context_index, query_index, method, budget)
        if row_key in completed:
            return
        row = {
            "context_index": context_index,
            "context_id": example.get("_id", example.get("id", example.get("index"))),
            "query_index": query_index,
            "method": method,
            "budget": budget,
            "context_tokens": stats["n"],
            "truncated": truncated_contexts[context_index],
            "query_tokens": len(query_ids),
            "protect": stats["prot"],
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
            "score_seconds": score_seconds,
            "probe_wall_seconds": probe_wall_seconds,
            "via_fork": via_fork,
            "K_layers": list(stats["K_layers"]),
        }
        if args.task in EXTRA_TASKS:
            row.update(example["metadata"])
        if primary_prediction is not None:
            row["primary_prediction"] = primary_prediction
        if gather_seconds is not None:
            row["gather_seconds"] = gather_seconds
        payload["rows"].append(row)
        completed.add(row_key)
        payload["summary"] = summarize(payload["rows"], args.task)
        save_json(out, payload)

    for context_index, (example, ctx_ids, query_data, prot) in enumerate(prepared):
        required_rows = [("no_prune", None)] + [
            (method, budget)
            for method in args.methods
            for budget in args.budgets
        ]
        if all(
            key(context_index, query_index, method, budget) in completed
            for query_index in range(len(query_data))
            for method, budget in required_rows
        ):
            continue
        n = len(ctx_ids)
        parent = f"t12:{args.task}:{context_index}:parent"
        live = set()
        try:
            probe = [name for name in ("snapkv", "kvzap") if name in args.methods]
            create_cfg = {
                "compact_at": n,
                "p": 1.0,
                "protect": prot,
                "budget": "flat",
                "session": {"key": parent, "op": "create"},
                "forks": [],
            }
            if probe:
                create_cfg["probe"] = probe
            create_stats = None
            for query_index, (
                query_ids, label, turn_task, max_new, score_needles
            ) in enumerate(query_data):
                if query_index and key(
                    context_index, query_index, "no_prune", None
                ) in completed:
                    continue
                cfg = create_cfg if query_index == 0 else {"session": {"key": parent, "op": "reuse"}}
                prediction, token_ids, seconds, stats = generate(
                    llm, ctx_ids + query_ids, max_new, cfg
                )
                if query_index == 0:
                    create_stats = stats
                    live.add(parent)
                add_row(context_index, example, query_index, query_ids, label,
                        turn_task, score_needles, "no_prune", None,
                        prediction, token_ids, seconds, stats, 0.0, 0.0, False,
                        primary_prediction=prediction)

            for method, budget in (
                ("ours", "lpow1.0"),
                ("ours_flat", "flat"),
                ("ours_pyramid", "pyramid"),
                ("ours_adakv", "adakv"),
            ):
                if method not in args.methods:
                    continue
                for p in args.budgets:
                    missing = [
                        query_index
                        for query_index in range(len(query_data))
                        if key(context_index, query_index, method, p)
                        not in completed
                    ]
                    if not missing:
                        continue
                    session_key = f"t12:{args.task}:{context_index}:{method}:{p:g}"
                    fork_stats = kvc_plugin.fork_session(
                        llm,
                        parent,
                        [{
                            "key": session_key,
                            "p": p,
                            "budget": budget,
                            "method": "umax",
                        }],
                    )[session_key]
                    live.add(session_key)
                    for query_index in missing:
                        query_ids, label, turn_task, max_new, score_needles = query_data[query_index]
                        prediction, token_ids, seconds, stats = generate(
                            llm, ctx_ids + query_ids, max_new,
                            {"session": {"key": session_key, "op": "reuse"}},
                        )
                        add_row(context_index, example, query_index, query_ids, label,
                                turn_task, score_needles, method, p,
                                prediction, token_ids, seconds, stats,
                                create_stats["score_seconds"], 0.0, True,
                                gather_seconds=fork_stats["gather_seconds"])
                    kvc_plugin.release_session(llm, session_key)
                    live.remove(session_key)

            probe_wall = 0.0
            if "kvzip" in args.methods:
                s = 0
                for a_ids, _, repeat_ids in reconstruction_pairs_ids(tok, ctx_ids, suffix_ids, KVZIP_CHUNK):
                    e = s + len(a_ids)
                    _, _, seconds, _ = generate(
                        llm,
                        ctx_ids + repeat_ids,
                        1,
                        {
                            "session": {"key": parent, "op": "reuse"},
                            "probe": {"kvzip": {"start": s, "end": e, "sink": min(N_SINK, s)}},
                        },
                    )
                    probe_wall += seconds
                    s = e
                assert s == n

            method_map = {
                "snapkv": "snapkv_qa",
                "kvzip": "kvzip",
                "kvzap": "kvzap",
                "triattention": "triattention",
                "keydiff": "keydiff",
            }
            for method in (name for name in ("snapkv", "kvzap", "kvzip", "triattention", "keydiff") if name in args.methods):
                for p in args.budgets:
                    missing = [
                        query_index
                        for query_index in range(len(query_data))
                        if key(context_index, query_index, method, p)
                        not in completed
                    ]
                    if not missing:
                        continue
                    session_key = f"t12:{args.task}:{context_index}:{method}:{p:g}"
                    fork_stats = kvc_plugin.fork_session(
                        llm,
                        parent,
                        [{
                            "key": session_key,
                            "p": p,
                            "budget": (
                                "kvzip_global" if method in ("kvzip", "kvzap") else "flat"
                            ),
                            "method": method_map[method],
                        }],
                    )[session_key]
                    live.add(session_key)
                    score_seconds = kvc_plugin.probe_seconds(llm, parent, method)
                    for query_index in missing:
                        query_ids, label, turn_task, max_new, score_needles = query_data[query_index]
                        prediction, token_ids, seconds, stats = generate(
                            llm, ctx_ids + query_ids, max_new,
                            {"session": {"key": session_key, "op": "reuse"}},
                        )
                        add_row(context_index, example, query_index, query_ids, label,
                                turn_task, score_needles, method, p,
                                prediction, token_ids, seconds, stats, score_seconds,
                                probe_wall if method == "kvzip" else 0.0, True,
                                gather_seconds=fork_stats["gather_seconds"])
                    kvc_plugin.release_session(llm, session_key)
                    live.remove(session_key)
            kvc_plugin.release_session(llm, parent)
            live.remove(parent)
            print(f"CONTEXT {context_index + 1}/{len(prepared)} n={n} prot={prot} free={manager.block_pool.get_num_free_blocks()} done", flush=True)
        finally:
            for session_key in list(live):
                kvc_plugin.release_session(llm, session_key, if_idle=True)
    payload["summary"] = summarize(payload["rows"], args.task)
    save_json(out, payload)


if __name__ == "__main__":
    main()
