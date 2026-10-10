#!/usr/bin/env python3
"""Record GDN features and ungated token LOO on actual sparse attention."""

import argparse
import atexit
import json
import os
import time
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_PLUGINS", "qwen38next_kvc")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np

from gate_table import aggregate_gate_table
from qwen38next_kvc.loo import KIND, LABEL

import qwen38next_kvc
from qwen38next_kvc.scorer import (
    FULL_LAYERS,
    LINEAR_LAYERS,
    NUM_GDN_HEADS,
    NUM_KV_HEADS,
    NUM_QUERY_HEADS,
    QSA_BLOCK_SIZE,
)
from vllm import LLM, SamplingParams

qwen38next_kvc.register()
assert qwen38next_kvc._REGISTERED

REPO = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = os.environ.get("KVC_MODEL", str(REPO / "models/Qwen3.8-Flash-Next-FP8"))
DEFAULT_DOCS = REPO / "data/corpus/nemotron_docs.json"
DUMMY = "__QWEN38NEXT_QSA_RECORD_SPLIT__"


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
        prefix,
        suffix,
        tokenizer.encode(prefix, add_special_tokens=False),
        tokenizer.encode(suffix, add_special_tokens=False),
    )


def normalize(values):
    return (values / np.maximum(values.max(axis=-1, keepdims=True), 1e-12)).astype(np.float16)


def atomic_npz(path, **arrays):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    os.replace(temporary, path)


def static_gate_weights(gate_heads):
    gqa = NUM_QUERY_HEADS // NUM_KV_HEADS
    return gate_heads.reshape(len(FULL_LAYERS), NUM_KV_HEADS, gqa).max(2).mean(1)


def load_rollouts(path, index, doc, context_ids, args):
    row = json.loads(path.read_text())
    assert row["index"] == index
    assert row.get("model", args.model) == args.model, (
        f"{path} holds rollouts of {row.get('model')}, not {args.model}"
    )
    assert row["doc_id"] == str(doc["id"])
    assert row["subset"] == str(doc["subset"])
    assert row["context_ids"] == context_ids
    assert row["sampling"] == {
        "m": args.m,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "min_tokens": args.min_tokens,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    rollouts = row["rollouts"]
    assert len(rollouts) == args.m
    output = []
    for rollout in rollouts:
        ids = rollout["ids"]
        assert ids and all(type(token) is int and token >= 0 for token in ids)
        assert isinstance(rollout["text"], str)
        output.append((ids, rollout["text"]))
    return output


def refresh_static_weights(out_dir):
    rows = []
    tokens = []
    for path in sorted(out_dir.glob("doc_*.npz")):
        with np.load(path) as source:
            rows.append(source["gate_layer_weights"].astype(np.float64))
            tokens.append(int(source["n_ctx"]))
    if not rows:
        return
    weights = np.average(np.stack(rows), axis=0, weights=np.asarray(tokens))
    weights /= weights.mean()
    atomic_npz(
        out_dir / "static_layer_weights.npz",
        weights=weights.astype(np.float32),
        full_layers=np.asarray(FULL_LAYERS, dtype=np.int32),
        documents=np.asarray(len(rows), dtype=np.int64),
        tokens=np.asarray(sum(tokens), dtype=np.int64),
        definition=np.asarray(
            "token-weighted mean prefill output-gate weight; normalized to layer mean 1"
        ),
    )
    aggregate_gate_table(out_dir, out_dir / "gate_heads_qwen38next.npz")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--docs", default=str(DEFAULT_DOCS))
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rollouts-dir")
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
    parser.add_argument("--gate-tokens", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    assert args.limit >= 0 and args.max_ctx > 0 and args.m > 0
    assert 0 < args.min_tokens <= args.max_tokens
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = json.loads(Path(args.docs).read_text())
    if args.limit:
        docs = docs[: args.limit]

    started = time.perf_counter()
    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=int(os.environ.get("KVC_TP", "1")),
        max_model_len=args.max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=args.max_model_len,
        gpu_memory_utilization=args.gpu_util,
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_flashinfer_autotune=False,
        language_model_only=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=args.seed,
    )
    atexit.register(llm.llm_engine.engine_core.shutdown)
    tokenizer = llm.get_tokenizer()
    prefix_text, suffix_text, prefix_ids, suffix_ids = chat_split(tokenizer)
    print(
        f"ENGINE load_seconds={time.perf_counter() - started:.3f} "
        f"prefix={len(prefix_ids)} suffix={len(suffix_ids)}",
        flush=True,
    )

    rollout_params = None
    if not args.rollouts_dir:
        rollout_params = SamplingParams(
            n=args.m,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            min_tokens=args.min_tokens,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
    processed = 0
    for index, doc in enumerate(docs):
        destination = out_dir / f"doc_{index:05d}.npz"
        if destination.exists():
            if not args.resume:
                raise FileExistsError(f"{destination} exists; pass --resume")
            with np.load(destination) as previous:
                previous_meta = json.loads(str(previous["meta_json"]))
                previous_model = previous_meta["model"]
                if LABEL not in previous or previous_meta.get("label_kind") != KIND:
                    raise ValueError(f"{destination} does not contain sparse LOO labels; use another --out-dir")
            if previous_model != args.model:
                raise RuntimeError(
                    f"{destination} was recorded with {previous_model}, not {args.model}; use another --out-dir"
                )
            continue
        ctx_ids = tokenizer(
            doc["ctx"], add_special_tokens=False
        ).input_ids[-args.max_ctx :]
        remainder = (len(prefix_ids) + len(ctx_ids)) % QSA_BLOCK_SIZE
        if remainder:
            ctx_ids = ctx_ids[:-remainder]
        context_ids = prefix_ids + ctx_ids
        n = len(context_ids)
        assert n and n % QSA_BLOCK_SIZE == 0
        if n + len(suffix_ids) + args.max_tokens + 1 > args.max_model_len:
            raise RuntimeError(f"doc {index} exceeds max_model_len")

        doc_started = time.perf_counter()
        if args.rollouts_dir:
            rollout_rows = load_rollouts(
                Path(args.rollouts_dir) / f"doc_{index:05d}.json",
                index,
                doc,
                context_ids,
                args,
            )
            generation_seconds = 0.0
        else:
            generation_started = time.perf_counter()
            generated = llm.generate(
                [{"prompt_token_ids": context_ids + suffix_ids}],
                rollout_params,
                use_tqdm=False,
            )[0]
            assert len(generated.outputs) == args.m
            generation_seconds = time.perf_counter() - generation_started
            rollout_rows = [
                (list(map(int, output.token_ids)), output.text)
                for output in generated.outputs
            ]
        records = []
        rollout_ids = []
        rollout_text = []
        replay_seconds = 0.0
        for rollout_index, (ids, text) in enumerate(rollout_rows):
            assert ids
            prompt = context_ids + suffix_ids + ids
            cfg = {
                "compact_at": n,
                "p": 1.0,
                "protect": len(prefix_ids),
                "method": "identity",
                "budget": "flat",
                "record": {
                    "start": n + len(suffix_ids),
                    "end": len(prompt),
                    "features": rollout_index == 0,
                    "gate_tokens": args.gate_tokens and rollout_index == 0,
                },
            }
            params = SamplingParams(
                temperature=0.0,
                max_tokens=1,
                extra_args={"kvc": cfg},
            )
            replay_started = time.perf_counter()
            output = llm.generate(
                [{"prompt_token_ids": prompt}], params, use_tqdm=False
            )[0]
            replay_seconds += time.perf_counter() - replay_started
            records.append(qwen38next_kvc.pop_record(llm, output.request_id))
            qwen38next_kvc.pop_stats(llm, output.request_id)
            rollout_ids.extend(ids)
            rollout_text.append(text)

        first = records[0]
        feats = first["feats"]
        gate_heads = first["gate_heads"]
        gate_tokens = first["gate_tokens"]
        assert feats is not None and gate_heads is not None
        assert feats.shape == (
            len(LINEAR_LAYERS), n, NUM_GDN_HEADS, 3
        ) and feats.dtype == np.float16
        assert gate_heads.shape == (len(FULL_LAYERS), NUM_QUERY_HEADS)
        if args.gate_tokens:
            assert gate_tokens.shape == (
                len(FULL_LAYERS), n, NUM_QUERY_HEADS
            ) and gate_tokens.dtype == np.float16
        else:
            assert gate_tokens is None
        assert all(record["n"] == n for record in records)
        assert all(record["feats"] is None for record in records[1:])
        assert all(record["gate_tokens"] is None for record in records[1:])

        umax = np.maximum.reduce([record["u_max_kv"] for record in records]).astype(np.float32)
        loo_rows = np.sum([record["loo_rows"] for record in records], axis=0)
        assert np.all(loo_rows == sum(len(ids) for ids, _ in rollout_rows))
        assert umax.shape == (len(FULL_LAYERS), NUM_KV_HEADS, n)
        # Original labels normalize over document tokens, excluding the fixed chat prefix.
        umax[..., :len(prefix_ids)] = 0
        labels = normalize(umax)
        gates = static_gate_weights(gate_heads).astype(np.float32)

        lengths = np.asarray(
            [len(ids) for ids, _ in rollout_rows], dtype=np.int64
        )
        offsets = np.concatenate(([0], np.cumsum(lengths))).astype(np.int64)
        meta = {
            "model": args.model,
            "definition": (
                "joint-query-head ungated LOO after W_O on actual fixed QSA token support; "
                "max over all self-rollout rows, max-normalized per layer and KV head"
            ),
            "label_kind": KIND,
            "label_unit": "kv_token",
            "support": "native QSA selected tokens including causal tail; fixed during deletion",
            "output_projection": "dequantized checkpoint W_O; no activation quantization in counterfactual",
            "sampling": {
                "m": args.m,
                "temperature": args.temperature,
                "top_p": args.top_p,
                "top_k": args.top_k,
                "min_tokens": args.min_tokens,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
            },
            "prefix_text": prefix_text,
            "suffix_text": suffix_text,
            "rollout_source": "precomputed" if args.rollouts_dir else "inline",
            "timing": {
                "generation_seconds": generation_seconds,
                "replay_seconds": replay_seconds,
            },
        }
        atomic_npz(
            destination,
            feats=feats,
            label_umax=labels,
            u_max_kv=umax,
            loo_rows=loo_rows,
            gate_heads=gate_heads.astype(np.float32),
            gate_layer_weights=gates,
            rollout_ids=np.asarray(rollout_ids, dtype=np.int32),
            rollout_offsets=offsets,
            rollout_text=np.asarray(rollout_text),
            n_ctx=np.asarray(n, dtype=np.int64),
            n_blocks=np.asarray(n // QSA_BLOCK_SIZE, dtype=np.int64),
            block_size=np.asarray(QSA_BLOCK_SIZE, dtype=np.int64),
            prefix_length=np.asarray(len(prefix_ids), dtype=np.int64),
            suffix_length=np.asarray(len(suffix_ids), dtype=np.int64),
            doc_id=np.asarray(str(doc["id"])),
            subset=np.asarray(str(doc["subset"])),
            linear_layers=np.asarray(LINEAR_LAYERS, dtype=np.int32),
            full_layers=np.asarray(FULL_LAYERS, dtype=np.int32),
            meta_json=np.asarray(json.dumps(meta, sort_keys=True)),
            **({"gate_tokens": gate_tokens} if gate_tokens is not None else {}),
        )
        processed += 1
        print(
            f"RECORDED doc={index} n={n} label=ungated_sparse_loo rows={int(loo_rows[0])} "
            f"label_min_median_max={labels.min():.4g}/{np.median(labels):.4g}/{labels.max():.4g} "
            f"generation_seconds={generation_seconds:.3f} "
            f"replay_seconds={replay_seconds:.3f} "
            f"seconds={time.perf_counter() - doc_started:.3f} path={destination}",
            flush=True,
        )
    refresh_static_weights(out_dir)
    print(f"QWEN38NEXT_QSA_RECORD_DONE processed={processed}", flush=True)


if __name__ == "__main__":
    main()
