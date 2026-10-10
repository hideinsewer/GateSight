#!/usr/bin/env python3
"""Measure Qwen3.8-27B scoring time on SCBench QA contexts."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

from dataset_fetch import ensure_scbench_task
from paths import RESULTS, recorded, save_json
import scbench_eval as se
from kvzip_prompts import KVZIP_CHUNK, N_SINK, chat_split_texts, reconstruction_pairs_ids

kvc_plugin = se.kvc_plugin
from kvc_plugin import worker_patch as _wp

SCORER_CALLS = []
_scorer_scores = _wp.scorer_scores


def _timed_scorer_scores(*args, **kwargs):
    torch.cuda.synchronize()
    started = time.perf_counter()
    out = _scorer_scores(*args, **kwargs)
    torch.cuda.synchronize()
    SCORER_CALLS.append(time.perf_counter() - started)
    return out


_wp.scorer_scores = _timed_scorer_scores
DELIM = "[SEPSEPSEP]"




def chat_parts(tok):
    head = tok.apply_chat_template([{"role": "user", "content": DELIM}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False).partition(DELIM)[0]
    tail = tok.apply_chat_template([{"role": "system", "content": ""},
                                    {"role": "user", "content": DELIM + "Summarize the text above in one sentence."}],
                                   add_generation_prompt=True, tokenize=False, enable_thinking=False).partition(DELIM)[2]
    return head, tail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384, 65536, 260096])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS / "qwen38_27b/scoring_cost.json")
    args = ap.parse_args()
    assert args.lengths and all(length > 0 for length in args.lengths) and args.repeats > 0
    max_len = max(args.lengths)
    reserve = getattr(se, "GENERATION_RESERVE", 2048)
    tp = int(os.environ.get("KVC_TP", "1"))
    llm = se.LLM(
        model=se.MODEL, dtype="bfloat16", max_model_len=max_len + reserve, max_num_seqs=1,
        max_num_batched_tokens=8192, gpu_memory_utilization=float(os.environ.get("KVC_GPU_UTIL", "0.90")),
        tensor_parallel_size=tp, distributed_executor_backend="mp" if tp > 1 else "uni",
        enforce_eager=True, enable_prefix_caching=False, async_scheduling=False,
        limit_mm_per_prompt={"image": 0, "video": 0}, seed=0,
    )
    print(f"KVC_PLUGIN {os.path.abspath(kvc_plugin.__file__)}", flush=True)
    print(f"KVC_WORKER_PATCH {os.path.abspath(_wp.__file__)} patched={_wp.scorer_scores is _timed_scorer_scores}", flush=True)
    tok = llm.get_tokenizer()
    _, _, _, suffix_ids = chat_split_texts(tok)
    head, tail = chat_parts(tok)
    prefix_ids = tok(head, add_special_tokens=False).input_ids
    query_ids = tok(tail, add_special_tokens=False).input_ids
    pool = []
    source = ensure_scbench_task("scbench_qa_eng")
    for text in pq.read_table(source).column("context").to_pylist():
        pool += tok(text, add_special_tokens=False).input_ids
        if len(pool) >= max_len:
            break
    assert len(pool) >= max_len, len(pool)

    config = {"model": recorded(se.MODEL), "tensor_parallel": tp, "plugin": recorded(kvc_plugin.__file__),
              "scorer": recorded(os.environ.get("KVC_SCORER_PATH")), "tri_stats": recorded(os.environ.get("KVC_TRI_STATS")),
              "lengths": args.lengths, "repeats": args.repeats, "source": recorded(source), "kvzip_chunk": KVZIP_CHUNK}
    payload = {"config": config, "rows": []}
    plan = [(args.lengths[0], True)] + [(n, False) for n in args.lengths for _ in range(args.repeats)]
    for run, (length, warmup) in enumerate(plan):
        ctx_ids = prefix_ids + pool[: length - len(prefix_ids)]
        n, prot = len(ctx_ids), len(prefix_ids)
        create = {"compact_at": n, "p": 1.0, "protect": prot, "budget": "flat", "forks": []}
        row = {"length": length, "n": n, "warmup": warmup}
        _, _, row["prefill_plain_wall"], _ = se.generate(llm, ctx_ids + query_ids, 1, None)

        live = []
        try:
            parent = f"cost:{run}:A"
            SCORER_CALLS.clear()
            _, _, row["prefill_gatesight_wall"], stats = se.generate(
                llm, ctx_ids + query_ids, 1, {**create, "session": {"key": parent, "op": "create"}})
            live.append(parent)
            row["gatesight"] = sum(SCORER_CALLS)
            score_total = stats["score_seconds"]
            for method in ("triattention", "keydiff"):
                key = f"cost:{run}:{method}"
                kvc_plugin.fork_session(llm, parent, [{"key": key, "p": 0.5, "budget": "flat", "method": method}])
                live.append(key)
                row[method] = kvc_plugin.probe_seconds(llm, parent, method)
                kvc_plugin.release_session(llm, key)
                live.remove(key)
            wall, s = 0.0, 0
            for a_ids, _, repeat_ids in reconstruction_pairs_ids(tok, ctx_ids, suffix_ids, KVZIP_CHUNK):
                e = s + len(a_ids)
                _, _, seconds, _ = se.generate(llm, ctx_ids + repeat_ids, 1, {
                    "session": {"key": parent, "op": "reuse"},
                    "probe": {"kvzip": {"start": s, "end": e, "sink": min(N_SINK, s)}}})
                wall += seconds
                s = e
            assert s == n
            row["kvzip_second_pass_wall"] = wall
            row["kvzip_probe"] = kvc_plugin.probe_seconds(llm, parent, "kvzip")
            kvc_plugin.release_session(llm, parent)
            live.remove(parent)

            parent = f"cost:{run}:B"
            _, _, row["prefill_snapkv_wall"], stats_b = se.generate(
                llm, ctx_ids + query_ids, 1, {**create, "session": {"key": parent, "op": "create"}, "probe": ["snapkv"]})
            live.append(parent)
            row["snapkv_probe"] = kvc_plugin.probe_seconds(llm, parent, "snapkv")
            row["snapkv_finalize"] = stats_b["score_seconds"] - score_total
            row["snapkv"] = row["snapkv_probe"] + max(row["snapkv_finalize"], 0.0)
            kvc_plugin.release_session(llm, parent)
            live.remove(parent)
        finally:
            for key in live:
                kvc_plugin.release_session(llm, key, if_idle=True)
        row["kvzip"] = row["kvzip_second_pass_wall"]
        payload["rows"].append(row)
        print("COST " + json.dumps(row), flush=True)
        save_json(args.out, payload)

    summary = {}
    for length in args.lengths:
        rows = [r for r in payload["rows"] if r["length"] == length and not r["warmup"]]
        summary[str(length)] = {m: statistics.median(r[m] for r in rows)
                                for m in ("gatesight",
                                          "triattention", "keydiff", "snapkv", "kvzip",
                                          "prefill_plain_wall", "prefill_gatesight_wall")}
    payload["summary_median_seconds"] = summary
    save_json(args.out, payload)
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
