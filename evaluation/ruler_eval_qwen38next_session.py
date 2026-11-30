#!/usr/bin/env python3
"""Evaluate RULER-4096 with Flash-Next sessions."""
import argparse
import atexit
import json
import itertools
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path

from paths import CONFIGS, MODELS, RESULTS, artifact_state, recorded, save_json

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_PLUGINS", "qwen38next_kvc")
os.environ.setdefault("KVC_STATS_KEYS", "1")
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")
os.environ.setdefault("KVC_SCORER_PATH", str(CONFIGS / "qwen38_flash_next/block_scorer.npz"))
os.environ.setdefault("KVC_TRI_STATS", str(CONFIGS / "qwen38_flash_next/tri_stats_qwen38next.npz"))
os.environ.setdefault("KVC_GATE_PATH", str(CONFIGS / "qwen38_flash_next/gate_heads_qwen38next.npz"))
os.environ.setdefault("KVC_KVZAP_PATH", str(CONFIGS / "qwen38_flash_next/kvzap_mlp.npz"))

import qwen38next_kvc as kvc_plugin
from qwen38next_kvc.scorer import QSA_BLOCK_SIZE, gate_layer_weights
from vllm import LLM, SamplingParams

from ruler_common import (
    BUDGETS, CHAT_HEAD, CHAT_TAIL, MAX_CTX, PARQUET, PARQUET_SHA256,
    PROTECT_CAP, TASKS, instruction_tokens, load_items, ruler_score,
)
from kvzip_prompts import (
    KVZIP_CHUNK,
    N_SINK,
    chat_split_texts,
    reconstruction_pairs_ids,
)

MODEL = os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-Flash-Next-FP8"))
OUT = RESULTS / "qwen38_flash_next/ruler_4096.json"
GPU_MEMORY_UTILIZATION = float(os.environ.get("KVC_GPU_UTIL", "0.95"))
TENSOR_PARALLEL = int(os.environ.get("KVC_TP", "1"))
MAX_MODEL_LEN = 16384
ARMS = ("no_prune", "ours", "ours_flat", "snapkv", "triattention", "kvzap", "kvzip", "keydiff")
DEFAULT_ARMS = ("no_prune", "ours", "snapkv", "triattention", "kvzip", "keydiff")
METHODS = {
    "ours": "paper_transfer",
    "ours_flat": "paper_transfer",
    "snapkv": "snapkv",
    "triattention": "triattention",
    "keydiff": "keydiff",
    "kvzap": "kvzap",
    "kvzip": "kvzip",
}


_STATS_SEQ = itertools.count()


def generate(llm, prompt, max_new, cfg):
    if cfg is not None:
        cfg.setdefault("stats_key", f"stats-{os.getpid()}-{next(_STATS_SEQ)}")
    started = time.perf_counter()
    request_output = llm.generate(
        [{"prompt_token_ids": prompt}],
        SamplingParams(temperature=0.0, max_tokens=max_new, extra_args={"kvc": cfg}),
        use_tqdm=False,
    )[0]
    seconds = time.perf_counter() - started
    out = request_output.outputs[0]
    stats = kvc_plugin.pop_stats(llm, (cfg or {}).get("stats_key") or request_output.request_id)
    return out.text, list(map(int, out.token_ids)), seconds, stats


def summary(payload):
    groups = defaultdict(list)
    for item in payload["items"].values():
        if "no_prune" in item["runs"]:
            groups[(item["task"], "no_prune", 1.0)].append(item["runs"]["no_prune"]["score"])
        for arm in ARMS[1:]:
            for p, row in item["runs"].get(arm, {}).items():
                groups[(item["task"], arm, float(p))].append(row["score"])
    print("RULER_TABLE task arm p mean n", flush=True)
    for (task, arm, p), values in sorted(groups.items()):
        print(f"RULER_ROW {task} {arm} {p:g} {statistics.fmean(values):.6f} {len(values)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=20)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--budgets", nargs="+", type=float, default=list(BUDGETS))
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(DEFAULT_ARMS))
    parser.add_argument("--ours-budget", choices=("flat", "gate"), default="gate",
                        help="layer budget of the ours arm; gate reads the gate table at KVC_GATE_PATH")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    assert all(0 < p <= 1 for p in args.budgets)
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    assert len(visible) == TENSOR_PARALLEL, (
        f"CUDA_VISIBLE_DEVICES must list exactly KVC_TP={TENSOR_PARALLEL} device(s)"
    )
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
    items = load_items(args.parquet, args.per_task, args.tasks)
    if args.limit is not None:
        items = items[: args.limit]
    config = {
        "task": "ruler",
        "tasks": args.tasks,
        "per_task": args.per_task,
        "limit": args.limit,
        "budgets": list(args.budgets),
        "arms": list(args.arms),
        "max_model_len": MAX_MODEL_LEN,
        "max_input": MAX_CTX,
        "model": recorded(MODEL),
        "model_family": "flashnext",
        "tensor_parallel": TENSOR_PARALLEL,
        "artifacts": artifact_state(
            scorer=os.environ["KVC_SCORER_PATH"],
            gate=os.environ["KVC_GATE_PATH"],
            tri_stats=os.environ["KVC_TRI_STATS"],
            **({"kvzap": os.environ["KVC_KVZAP_PATH"]} if "kvzap" in args.arms else {}),
        ),
        "scorer": recorded(scorer_path),
        "tri_stats": recorded(tri_stats),
        "session": True,
        "fork": True,
        "parquet": recorded(args.parquet),
        "parquet_sha256": PARQUET_SHA256,
    }
    gate_path = None
    if "ours" in args.arms and args.ours_budget == "gate":
        gate_path = os.environ["KVC_GATE_PATH"]
        weights = gate_layer_weights(gate_path, model=MODEL).tolist()
        print(f"GATE_BUDGET model={MODEL} path={gate_path} layer_weights={weights}", flush=True)
        config.update(ours_budget="gate", gate_path=recorded(gate_path), gate_layer_weights=weights)
    if args.out.exists():
        if not args.resume:
            raise FileExistsError(f"{args.out} exists; pass --resume")
        payload = json.loads(args.out.read_text())
        if payload.get("config") != config:
            raise ValueError("resume configuration differs; use a new --out or runner --result-name")
    else:
        payload = {"config": config, "items": {}, "summary": {}}
    completed = set(payload["items"])

    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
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
    _, _, _, kvzip_suffix_ids = chat_split_texts(tok)

    for raw in items:
        task, i = raw["task"], int(raw["i"])
        item_key = f"{task}#{i}"
        if item_key in completed:
            continue
        context = raw["context"]
        head = CHAT_HEAD + context
        tail = "\n" + raw["question"] + CHAT_TAIL + raw["answer_prefix"]
        ctx_ids = tok(head, add_special_tokens=False).input_ids
        full_ctx_ids = list(ctx_ids)
        if len(ctx_ids) > MAX_CTX:
            pre = tok(CHAT_HEAD, add_special_tokens=False).input_ids
            ctx_ids = pre + ctx_ids[-(MAX_CTX - len(pre)):]
        qp_ids = tok(tail, add_special_tokens=False).input_ids
        prot = instruction_tokens(context, tok, PROTECT_CAP)
        if prot and ctx_ids[:prot] != full_ctx_ids[:prot]:
            prot = 0
        # The QSA block table is 4-token granular: compact_at and protect must
        # both be multiples of QSA_BLOCK_SIZE (scorer.py asserts this). Pad with
        # a newline token, exactly as the supplemental-task runner does.
        pad_id = tok("\n", add_special_tokens=False).input_ids[0]
        unpadded_n, unpadded_prot = len(ctx_ids), prot
        if prot:
            gap = -prot % QSA_BLOCK_SIZE
            if gap:
                ctx_ids[prot:prot] = [pad_id] * gap
                prot += gap
        gap = -len(ctx_ids) % QSA_BLOCK_SIZE
        if gap:
            ctx_ids.extend([pad_id] * gap)
        n = len(ctx_ids)
        answers = list(raw["answer"])
        max_new = int(raw["max_new_tokens"])
        parent = f"ruler:{task}:{i}:parent"
        live = set()
        try:
            cfg = {
                "compact_at": n,
                "p": 1.0,
                "protect": prot,
                "method": "identity",
                "budget": "flat",
                "session": {"key": parent, "op": "create"},
                "probe": list(dict.fromkeys(
                    METHODS[arm] for arm in args.arms if arm not in ("no_prune", "kvzip")
                )),
            }
            print(f"RULER_ITEM_START {item_key} n={n} prot={prot}", flush=True)
            prediction, token_ids, seconds, parent_stats = generate(
                llm, ctx_ids + qp_ids, max_new, cfg
            )
            live.add(parent)
            report = {
                "task": task,
                "i": i,
                "n": n,
                "protect": prot,
                "n_unpadded": unpadded_n,
                "protect_unpadded": unpadded_prot,
                "padding_tokens": n - unpadded_n + (prot - unpadded_prot),
                "answers": answers,
                "max_new_tokens": max_new,
                "runs": {},
                "score_seconds": {},
                "probe_wall_seconds": {},
            }
            if "no_prune" in args.arms:
                report["runs"]["no_prune"] = {
                    "prediction": prediction,
                    "token_ids": token_ids,
                    "score": ruler_score(prediction, answers, task),
                    "seconds": seconds,
                    "K_layers": list(parent_stats["K_layers"]),
                }

            kvzip_probe_wall = 0.0
            if "kvzip" in args.arms:
                target_start = 0
                pairs = reconstruction_pairs_ids(tok, ctx_ids, kvzip_suffix_ids, KVZIP_CHUNK)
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

            for arm in (a for a in args.arms if a != "no_prune"):
                method = METHODS[arm]
                budget_cfg = (
                    {"budget": "kvzip_global"} if arm in ("kvzip", "kvzap")
                    else {"budget": "gate", "gate_path": gate_path} if arm == "ours" and gate_path
                    else {"budget": "flat"}
                )
                score_seconds = kvc_plugin.probe_seconds(llm, parent, method)
                report["score_seconds"][arm] = score_seconds
                report["probe_wall_seconds"][arm] = (
                    kvzip_probe_wall if arm == "kvzip" else 0.0
                )
                for budget in args.budgets:
                    session_key = f"ruler:{task}:{i}:{arm}:{budget:g}"
                    fork_stats = kvc_plugin.fork_session(
                        llm,
                        parent,
                        [
                            {
                                "key": session_key,
                                "p": budget,
                                **budget_cfg,
                                "method": method,
                            }
                        ],
                    )[session_key]
                    live.add(session_key)
                    prediction, token_ids, seconds, stats = generate(
                        llm,
                        ctx_ids + qp_ids,
                        max_new,
                        {"session": {"key": session_key, "op": "reuse"}},
                    )
                    report["runs"].setdefault(arm, {})[f"{budget:g}"] = {
                        "prediction": prediction,
                        "token_ids": token_ids,
                        "score": ruler_score(prediction, answers, task),
                        "seconds": seconds,
                        "K_layers": list(stats["K_layers"]),
                        "gather_seconds": fork_stats["gather_seconds"],
                    }
            payload["items"][item_key] = report
            payload["summary"] = summary_counts(payload)
            save_json(args.out, payload)
            print(f"RULER_ITEM {item_key} n={n} prot={prot} done", flush=True)
        finally:
            for session_key in list(live):
                try:
                    kvc_plugin.release_session(llm, session_key)
                except (KeyError, RuntimeError):
                    pass
            live.clear()

    summary(payload)
    save_json(args.out, payload)


def summary_counts(payload):
    counted = defaultdict(int)
    for item in payload["items"].values():
        counted[item["task"]] += 1
    return {task: {"items": n} for task, n in counted.items()}


if __name__ == "__main__":
    main()
