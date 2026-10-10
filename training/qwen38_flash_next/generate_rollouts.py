#!/usr/bin/env python3
"""Generate Flash-Next self-rollouts with CUDA graphs for later QSA replay."""

import argparse
import atexit
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from vllm import LLM, SamplingParams

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = os.environ.get("KVC_MODEL", str(REPO / "models/Qwen3.8-Flash-Next-FP8"))
DEFAULT_DOCS = REPO / "data/corpus/nemotron_docs.json"
DUMMY = "__QWEN38NEXT_ROLLOUT_SPLIT__"
QSA_BLOCK_SIZE = 4


def chat_split(tokenizer):
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": DUMMY}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    assert rendered.count(DUMMY) == 1
    prefix, suffix = rendered.split(DUMMY)
    return (
        tokenizer.encode(prefix, add_special_tokens=False),
        tokenizer.encode(suffix, add_special_tokens=False),
    )


def atomic_json(path, payload):
    temporary = path.with_suffix(".tmp.json")
    temporary.write_text(json.dumps(payload, ensure_ascii=False))
    os.replace(temporary, path)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-ctx", type=int, default=2048)
    parser.add_argument("--m", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--min-tokens", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-util", type=float, default=0.95)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    assert args.limit >= 0 and args.max_ctx > 0 and args.m > 0
    assert 0 < args.min_tokens <= args.max_tokens
    docs = json.loads(Path(args.docs).read_text())
    if args.limit:
        docs = docs[: args.limit]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=int(os.environ.get("KVC_TP", "1")),
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
        enforce_eager=False,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_flashinfer_autotune=False,
        language_model_only=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=args.seed,
    )
    atexit.register(llm.llm_engine.engine_core.shutdown)
    tokenizer = llm.get_tokenizer()
    prefix_ids, suffix_ids = chat_split(tokenizer)
    print(f"ENGINE load_seconds={time.perf_counter() - started:.3f}", flush=True)
    params = SamplingParams(
        n=args.m,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        seed=args.seed,
    )
    sampling = {
        "m": args.m,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }

    processed = 0
    for index, doc in enumerate(docs):
        destination = out_dir / f"doc_{index:05d}.json"
        if destination.exists():
            if not args.resume:
                raise FileExistsError(f"{destination} exists; pass --resume")
            previous = json.loads(destination.read_text()).get("model", args.model)
            if previous != args.model:
                raise RuntimeError(
                    f"{destination} was generated with {previous}, not {args.model}; use another --out-dir"
                )
            continue
        ctx_ids = tokenizer(doc["ctx"], add_special_tokens=False).input_ids[
            -args.max_ctx :
        ]
        remainder = (len(prefix_ids) + len(ctx_ids)) % QSA_BLOCK_SIZE
        if remainder:
            ctx_ids = ctx_ids[:-remainder]
        context_ids = prefix_ids + ctx_ids
        assert context_ids and len(context_ids) % QSA_BLOCK_SIZE == 0
        assert (
            len(context_ids) + len(suffix_ids) + args.max_tokens
            <= args.max_model_len
        )

        generation_started = time.perf_counter()
        generated = llm.generate(
            [{"prompt_token_ids": context_ids + suffix_ids}],
            params,
            use_tqdm=False,
        )[0]
        seconds = time.perf_counter() - generation_started
        assert len(generated.outputs) == args.m
        rollouts = [
            {
                "ids": list(map(int, output.token_ids)),
                "text": output.text,
                "finish": output.finish_reason,
            }
            for output in generated.outputs
        ]
        assert all(row["ids"] for row in rollouts)
        rows = sum(len(row["ids"]) for row in rollouts)
        atomic_json(
            destination,
            {
                "index": index,
                "doc_id": str(doc["id"]),
                "subset": str(doc["subset"]),
                "model": args.model,
                "context_ids": context_ids,
                "sampling": sampling,
                "rollouts": rollouts,
            },
        )
        processed += 1
        print(
            f"ROLLOUT doc={index} rows={rows} seconds={seconds:.3f} "
            f"tokens_per_second={rows / seconds:.3f} path={destination}",
            flush=True,
        )
    print(f"QWEN38NEXT_ROLLOUT_DONE processed={processed}", flush=True)


if __name__ == "__main__":
    main()
