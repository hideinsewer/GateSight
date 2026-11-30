#!/usr/bin/env python3
import argparse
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
os.environ.setdefault("VLLM_PLUGINS", "kvc")
os.environ.setdefault("KVC_STATS_KEYS", "1")
os.environ.setdefault("KVC_SCORER_PATH", str(CONFIGS / "qwen38_27b/mlp_scorers_umax.npz"))
os.environ.setdefault("KVC_TRI_STATS", str(CONFIGS / "qwen38_27b/tri_stats.npz"))
os.environ.setdefault("KVC_GATE_PATH", str(CONFIGS / "qwen38_27b/gate_heads.json"))
os.environ.setdefault("KVC_KVZAP_PATH", str(CONFIGS / "qwen38_27b/kvzap_mlp.npz"))

import kvc_plugin
from vllm import LLM, SamplingParams

from ruler_common import (
    BUDGETS, CHAT_HEAD, CHAT_TAIL, MAX_CTX, PARQUET, PARQUET_SHA256,
    PROTECT_CAP, TASKS, instruction_tokens, load_items, ruler_score,
)
from kvzip_prompts import KVZIP_CHUNK, N_SINK, chat_split_texts, reconstruction_pairs_ids

FAMILY_RULES = {"ours": "lpow1.0", "ours_flat": "flat", "ours_pyramid": "pyramid"}
BASELINE_ARMS = {
    "ours_adakv": ("umax", "adakv"),
    "snapkv": ("snapkv_qa", "flat"),
    "kvzip": ("kvzip", "kvzip_global"),
    "kvzap": ("kvzap", "kvzip_global"),
    "triattention": ("triattention", "flat"),
    "keydiff": ("keydiff", "flat"),
}
DEFAULT_ARMS = ["ours", "snapkv", "kvzip", "triattention", "keydiff"]

MODEL = os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-27B"))
OUT = RESULTS / "qwen38_27b/ruler_4096.json"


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
        groups[(item["task"], "no_prune", 1.0)].append(item["runs"]["no_prune"]["score"])
        for method, runs in item["runs"].items():
            if method != "no_prune":
                for p, row in runs.items():
                    groups[(item["task"], method, float(p))].append(row["score"])
    print("RULER_TABLE task method p mean n", flush=True)
    for (task, method, p), values in sorted(groups.items()):
        print(f"RULER_ROW {task} {method} {p:g} {statistics.fmean(values):.6f} {len(values)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-task", type=int, default=20)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--parquet", type=Path, default=PARQUET)
    parser.add_argument("--budgets", nargs="+", type=float, default=list(BUDGETS))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--arms", nargs="+", default=DEFAULT_ARMS,
                        choices=(*FAMILY_RULES, *BASELINE_ARMS),
                        help="family arms use lpow1.0, flat, or PyramidKV layer budgets")
    args = parser.parse_args()
    tensor_parallel = int(os.environ.get("KVC_TP", "1"))
    visible = [d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
    assert len(visible) == tensor_parallel, f"CUDA_VISIBLE_DEVICES must list exactly KVC_TP={tensor_parallel} device(s)"
    plugin_path = os.path.abspath(kvc_plugin.__file__)
    print(f"KVC_PLUGIN {plugin_path}", flush=True)
    assert Path(plugin_path).resolve().parent.name == "kvc_plugin"
    if "kvzap" in args.arms:
        kvzap_path = os.environ["KVC_KVZAP_PATH"]
        assert Path(kvzap_path).is_file(), (
            f"missing KVzap scorer {kvzap_path!r}; train it via training/qwen38_27b/train_kvzap.py"
        )
    items = load_items(args.parquet, args.per_task, args.tasks)
    if args.limit is not None:
        items = items[: args.limit]
    config = {
        "tasks": args.tasks, "per_task": args.per_task, "limit": args.limit,
        "budgets": list(args.budgets), "model": recorded(MODEL),
        "model_family": "27b",
        "tensor_parallel": tensor_parallel,
        "artifacts": artifact_state(
            scorer=os.environ["KVC_SCORER_PATH"],
            gate=os.environ["KVC_GATE_PATH"],
            tri_stats=os.environ["KVC_TRI_STATS"],
            **({"kvzap": os.environ["KVC_KVZAP_PATH"]} if "kvzap" in args.arms else {}),
        ),
        "parquet": recorded(args.parquet),
        "parquet_sha256": PARQUET_SHA256,
        "max_model_len": 16384,
    }
    if args.out.exists():
        if not args.resume:
            raise FileExistsError(f"{args.out} exists; pass --resume")
        payload = json.loads(args.out.read_text())
        if payload.get("config") != config:
            raise ValueError("resume configuration differs; use a new --out or runner --result-name")
    else:
        payload = {"config": config, "items": {}}

    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        max_model_len=16384,
        max_num_seqs=1,
        tensor_parallel_size=tensor_parallel,
        distributed_executor_backend="mp" if tensor_parallel > 1 else "uni",
        max_num_batched_tokens=8192,
        gpu_memory_utilization=0.80,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=0,
    )
    tok = llm.get_tokenizer()
    _, _, _, suffix_ids = chat_split_texts(tok)
    for raw in items:
        task, i = raw["task"], int(raw["i"])
        item_key = f"{task}#{i}"
        existing = payload["items"].get(item_key)
        arm_budgets = {}
        for arm in args.arms:
            have = (existing.get("runs", {}).get(arm, {}) if existing else {})
            todo = tuple(p for p in args.budgets if f"{p:g}" not in have)
            if existing is None or todo:
                arm_budgets[arm] = todo if existing is not None else tuple(args.budgets)
        if not arm_budgets:
            continue
        family_arms = [a for a in arm_budgets if a in FAMILY_RULES]
        baseline_arms = [a for a in arm_budgets if a in BASELINE_ARMS]
        context = raw["context"]
        head = CHAT_HEAD + context
        tail = "\n" + raw["question"] + CHAT_TAIL + raw["answer_prefix"]
        ctx_ids = tok(head, add_special_tokens=False).input_ids
        full_ctx_ids = list(ctx_ids)
        if len(ctx_ids) > MAX_CTX:
            pre = tok(CHAT_HEAD, add_special_tokens=False).input_ids
            ctx_ids = pre + ctx_ids[-(MAX_CTX - len(pre)) :]
        qp_ids = tok(tail, add_special_tokens=False).input_ids
        n = len(ctx_ids)
        prot = instruction_tokens(context, tok, PROTECT_CAP)
        if prot and ctx_ids[:prot] != full_ctx_ids[:prot]:
            prot = 0
        answers = list(raw["answer"])
        max_new = int(raw["max_new_tokens"])
        parent = f"t12:ruler:{task}:{i}:parent"
        family_keys = {arm: {p: f"t12:ruler:{task}:{i}:{arm}:{p:g}" for p in args.budgets}
                       for arm in FAMILY_RULES}
        live = set()
        try:
            probes = [name for name in ("snapkv", "kvzap") if name in arm_budgets]
            cfg = {
                "compact_at": n,
                "p": 1.0,
                "protect": prot,
                "budget": "flat",
                "session": {"key": parent, "op": "create"},
                "forks": [{"key": family_keys[arm][p], "p": p, "budget": FAMILY_RULES[arm]}
                          for arm in family_arms for p in arm_budgets[arm]],
            }
            if probes:
                cfg["probe"] = probes
            text, ids, seconds, create_stats = generate(llm, ctx_ids + qp_ids, max_new, cfg)
            live.update([parent, *[family_keys[a][p] for a in family_arms for p in arm_budgets[a]]])
            no_prune_run = {"prediction": text, "token_ids": ids, "score": ruler_score(text, answers, task), "seconds": seconds, "K_layers": list(create_stats["K_layers"])}
            if existing is not None:
                no_prune_run = existing.get("runs", {}).get("no_prune", no_prune_run)
            score_sec = {(family_arms[0] if family_arms else "ours"): create_stats["score_seconds"]}
            if "ours_adakv" in arm_budgets:
                score_sec["ours_adakv"] = create_stats["score_seconds"]
            report = {
                "task": task,
                "i": i,
                "n": n,
                "protect": prot,
                "answers": answers,
                "runs": {"no_prune": no_prune_run},
                "score_seconds": score_sec,
                "probe_wall_seconds": {"kvzip": 0.0},
            }
            pairs = reconstruction_pairs_ids(tok, ctx_ids, suffix_ids, KVZIP_CHUNK) if "kvzip" in arm_budgets else []
            s = 0
            for a_ids, _, repeat_ids in pairs:
                e = s + len(a_ids)
                probe_cfg = {
                    "session": {"key": parent, "op": "reuse"},
                    "probe": {"kvzip": {"start": s, "end": e, "sink": min(N_SINK, s)}},
                }
                _, _, wall, _ = generate(llm, ctx_ids + repeat_ids, 1, probe_cfg)
                report["probe_wall_seconds"]["kvzip"] += wall
                s = e
            if "kvzip" in arm_budgets:
                assert s == n
            report["score_seconds"].update(kvc_plugin.probe_seconds(llm, parent))

            for arm in family_arms:
                report["runs"][arm] = dict(existing.get("runs", {}).get(arm, {})) if existing else {}
                for p in arm_budgets[arm]:
                    key = family_keys[arm][p]
                    text, ids, seconds, stats = generate(llm, ctx_ids + qp_ids, max_new, {"session": {"key": key, "op": "reuse"}})
                    report["runs"][arm][f"{p:g}"] = {"prediction": text, "token_ids": ids, "score": ruler_score(text, answers, task), "seconds": seconds, "K_layers": list(stats["K_layers"])}
                    kvc_plugin.release_session(llm, key)
                    live.remove(key)

            for label in baseline_arms:
                method, rule = BASELINE_ARMS[label]
                budgets = arm_budgets[label]
                keys = {p: f"t12:ruler:{task}:{i}:{label}:{p:g}" for p in budgets}
                fork_stats = kvc_plugin.fork_session(
                    llm,
                    parent,
                    [{"key": keys[p], "p": p, "budget": rule, "method": method} for p in budgets],
                )
                live.update(keys.values())
                report["runs"][label] = dict(existing.get("runs", {}).get(label, {})) if existing else {}
                for p in budgets:
                    key = keys[p]
                    text, ids, seconds, stats = generate(llm, ctx_ids + qp_ids, max_new, {"session": {"key": key, "op": "reuse"}})
                    report["runs"][label][f"{p:g}"] = {"prediction": text, "token_ids": ids, "score": ruler_score(text, answers, task), "seconds": seconds, "K_layers": list(stats["K_layers"]), "gather_seconds": fork_stats[key]["gather_seconds"]}
                    kvc_plugin.release_session(llm, key)
                    live.remove(key)
            report["score_seconds"].update(kvc_plugin.probe_seconds(llm, parent))
            kvc_plugin.release_session(llm, parent)
            live.remove(parent)
            if existing is not None:
                for name, runs in existing.get("runs", {}).items():
                    report["runs"].setdefault(name, runs)
                for name, value in existing.get("score_seconds", {}).items():
                    report["score_seconds"].setdefault(name, value)
                for name, value in existing.get("probe_wall_seconds", {}).items():
                    if not report["probe_wall_seconds"].get(name):
                        report["probe_wall_seconds"][name] = value
            payload["items"][item_key] = report
            save_json(args.out, payload)
            print(f"RULER_ITEM {item_key} n={n} prot={prot} done", flush=True)
        finally:
            for key in list(live):
                kvc_plugin.release_session(llm, key, if_idle=True)
    summary(payload)
    save_json(args.out, payload)


if __name__ == "__main__":
    main()
