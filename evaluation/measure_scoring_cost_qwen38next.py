#!/usr/bin/env python3
"""Measure Flash-Next scoring time on SCBench QA contexts."""
import argparse
import itertools
import json
import os
import statistics
import time
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_PLUGINS", "qwen38next_kvc")
os.environ.setdefault("KVC_STATS_KEYS", "1")
os.environ.setdefault("VLLM_USE_V2_MODEL_RUNNER", "1")

import pyarrow.parquet as pq

from dataset_fetch import ensure_scbench_task
from paths import CONFIGS, MODELS, RESULTS, recorded, save_json

os.environ.setdefault("KVC_SCORER_PATH", str(CONFIGS / "qwen38_flash_next/block_scorer.npz"))
os.environ.setdefault("KVC_TRI_STATS", str(CONFIGS / "qwen38_flash_next/tri_stats_qwen38next.npz"))

import qwen38next_kvc as kvc_plugin
from qwen38next_kvc import scorer as _sc
from vllm import LLM, SamplingParams

from kvzip_prompts import KVZIP_CHUNK, N_SINK, chat_split_texts, reconstruction_pairs_ids

MODEL = os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-Flash-Next-FP8"))
CHAT_HEAD = "<|im_start|>user\n"
CHAT_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
PROBES = {"gatesight": "paper_transfer", "snapkv": "snapkv", "triattention": "triattention", "keydiff": "keydiff"}
SEQ = itertools.count()


def generate(llm, prompt, cfg):
    cfg.setdefault("stats_key", f"stats-{os.getpid()}-{next(SEQ)}")
    started = time.perf_counter()
    llm.generate([{"prompt_token_ids": prompt}],
                 SamplingParams(temperature=0.0, max_tokens=1, extra_args={"kvc": cfg}), use_tqdm=False)
    seconds = time.perf_counter() - started
    kvc_plugin.pop_stats(llm, cfg["stats_key"])
    return seconds




def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384, 65536, 260096])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS / "qwen38_flash_next/scoring_cost.json")
    args = ap.parse_args()
    assert args.lengths and all(length > 0 and length % 4 == 0 for length in args.lengths) and args.repeats > 0
    tp = int(os.environ.get("KVC_TP", "2"))
    llm = LLM(
        model=MODEL, dtype="bfloat16", max_model_len=max(args.lengths) + 2048, max_num_seqs=1,
        max_num_batched_tokens=8192, gpu_memory_utilization=float(os.environ.get("KVC_GPU_UTIL", "0.90")),
        tensor_parallel_size=tp, enforce_eager=True, enable_prefix_caching=False, async_scheduling=False,
        enable_flashinfer_autotune=False, language_model_only=True,
        limit_mm_per_prompt={"image": 0, "video": 0}, seed=0,
    )
    print(f"KVC_PLUGIN {os.path.abspath(kvc_plugin.__file__)} SCORER {os.path.abspath(_sc.__file__)}", flush=True)
    tok = llm.get_tokenizer()
    _, _, _, suffix_ids = chat_split_texts(tok)
    head_ids = tok(CHAT_HEAD, add_special_tokens=False).input_ids
    query_ids = tok("\nSummarize the text above in one sentence." + CHAT_TAIL, add_special_tokens=False).input_ids
    pool = []
    source = ensure_scbench_task("scbench_qa_eng")
    for text in pq.read_table(source).column("context").to_pylist():
        pool += tok(text, add_special_tokens=False).input_ids
        if len(pool) >= max(args.lengths):
            break
    assert len(pool) >= max(args.lengths), len(pool)
    payload = {"config": {"model": recorded(MODEL), "tensor_parallel": tp, "plugin": recorded(kvc_plugin.__file__),
                          "scorer_module": recorded(_sc.__file__), "scorer": recorded(os.environ.get("KVC_SCORER_PATH")),
                          "tri_stats": recorded(os.environ.get("KVC_TRI_STATS")), "chunk": int(os.environ.get("KVC_SCORER_CHUNK", "8192")),
                          "lengths": args.lengths, "repeats": args.repeats, "source": recorded(source), "kvzip_chunk": KVZIP_CHUNK},
               "rows": []}
    plan = [(args.lengths[0], True)] + [(n, False) for n in args.lengths for _ in range(args.repeats)]
    for run, (length, warmup) in enumerate(plan):
        ctx_ids = head_ids + pool[: length - len(head_ids)]
        n, parent = len(ctx_ids), f"fn:{run}"
        assert n % 4 == 0, n
        row = {"length": length, "n": n, "warmup": warmup}
        row["create_wall"] = generate(llm, ctx_ids + query_ids, {
            "compact_at": n, "p": 1.0, "protect": 0, "method": "identity", "budget": "flat",
            "session": {"key": parent, "op": "create"}, "probe": list(PROBES.values())})
        try:
            for name, method in PROBES.items():
                row[name] = kvc_plugin.probe_seconds(llm, parent, method)
            wall, s = 0.0, 0
            for a_ids, _, repeat_ids in reconstruction_pairs_ids(tok, ctx_ids, suffix_ids, KVZIP_CHUNK):
                e = s + len(a_ids)
                wall += generate(llm, ctx_ids + repeat_ids, {
                    "session": {"key": parent, "op": "reuse"},
                    "probe": {"kvzip": {"start": s, "end": e, "sink": min(N_SINK, s)}}})
                s = e
            assert s == n
            row["kvzip"] = wall
            row["kvzip_probe"] = kvc_plugin.probe_seconds(llm, parent, "kvzip")
        finally:
            kvc_plugin.release_session(llm, parent)
        payload["rows"].append(row)
        print("FN " + json.dumps(row), flush=True)
        save_json(args.out, payload)
    payload["summary_median_seconds"] = {
        str(length): {m: statistics.median(r[m] for r in payload["rows"] if r["length"] == length and not r["warmup"])
                      for m in ("gatesight", "snapkv", "triattention", "keydiff", "kvzip", "create_wall")}
        for length in args.lengths}
    save_json(args.out, payload)
    print("SUMMARY " + json.dumps(payload["summary_median_seconds"]), flush=True)


if __name__ == "__main__":
    main()
