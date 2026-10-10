#!/usr/bin/env python3
"""Aggregate recorded prefill output gates for Flash-Next layer budgets."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from qwen38next_kvc.model_identity import checkpoint_identity

# Mirror qwen38next_kvc.scorer without importing torch or vLLM.
FULL_LAYERS = list(range(3, 48, 4))
NUM_QUERY_HEADS = 24
NUM_KV_HEADS = 2


def aggregate_gate_table(records_dir, out_path, limit=0, expected_model=None):
    assert limit >= 0
    if expected_model is not None:
        expected_model = checkpoint_identity(expected_model)
    paths = sorted(Path(records_dir).glob("doc_*.npz"))
    if limit > 0:
        paths = paths[:limit]
    if not paths:
        raise ValueError(f"no records in {records_dir}")
    heads_sum = np.zeros((len(FULL_LAYERS), NUM_QUERY_HEADS), dtype=np.float64)
    tokens = 0
    model = None
    for path in paths:
        with np.load(path) as source:
            heads = np.asarray(source["gate_heads"], dtype=np.float64)
            assert heads.shape == heads_sum.shape, (path, heads.shape)
            assert np.array_equal(source["full_layers"], FULL_LAYERS), path
            n_ctx = int(source["n_ctx"])
            assert n_ctx > 0 and np.isfinite(heads).all(), path
            record_model = checkpoint_identity(json.loads(str(source["meta_json"]))["model"])
            if expected_model is not None and record_model != expected_model:
                raise ValueError(f"model mismatch in {path}: {record_model!r} != {expected_model!r}")
            if model is None:
                model = record_model
            elif record_model != model:
                raise ValueError(f"model mismatch in {path}: {record_model!r} != {model!r}")
            heads_sum += heads * n_ctx
            tokens += n_ctx
    gate_heads = (heads_sum / tokens).astype(np.float32)
    gqa = NUM_QUERY_HEADS // NUM_KV_HEADS
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        gate_heads=gate_heads,
        full_layers=np.asarray(FULL_LAYERS, dtype=np.int32),
        gqa=np.asarray(gqa, dtype=np.int32),
        tokens=np.asarray(tokens, dtype=np.int64),
        documents=np.asarray(len(paths), dtype=np.int64),
        model=np.asarray(model),
        definition=np.asarray(
            "token-weighted mean over the recording corpus of the per-document prefill "
            "mean sigmoid output gate per query head; the allocator takes the max inside "
            "each GQA group, then the layer mean"
        ),
    )
    os.replace(temporary, out_path)
    return {
        "path": str(out_path),
        "documents": len(paths),
        "tokens": tokens,
        "layer_weights": gate_heads.astype(np.float64).reshape(
            len(FULL_LAYERS), NUM_KV_HEADS, gqa
        ).max(2).mean(1).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--model", help="require records from this checkpoint")
    args = parser.parse_args()
    summary = aggregate_gate_table(args.records, args.out, args.limit, args.model)
    print("GATE_TABLE " + json.dumps(summary))


if __name__ == "__main__":
    main()
