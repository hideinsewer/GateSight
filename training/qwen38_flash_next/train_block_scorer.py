#!/usr/bin/env python3
"""Train per-KV-head token scorers on ungated actual-sparse-attention LOO."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from qwen38next_kvc.scorer import FULL_LAYERS, LINEAR_LAYERS, NUM_KV_HEADS, QSA_BLOCK_SIZE
from qwen38next_kvc.loo import KIND, LABEL

SIGNALS = ("beta", "g", "vnorm")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="directory of doc_*.npz written by record_qsa.py")
    parser.add_argument("--out", help="output scorer (default: <data>/block_scorer.npz)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--window", type=int, default=6)
    parser.add_argument("--tokens-per-doc", type=int, default=500)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def previous_layers(fi, window):
    return [
        index for index, layer in enumerate(LINEAR_LAYERS)
        if layer < FULL_LAYERS[fi]
    ][-window:]


def build_x(doc, fi, window):
    raw = doc["feats"][previous_layers(fi, window)].astype(np.float32)
    clamped = np.stack(
        (
            np.clip(raw[..., 0], 0.0, 1.0),
            np.minimum(raw[..., 1], 0.0),
            np.maximum(raw[..., 2], 0.0),
        ),
        axis=-1,
    )
    return clamped.transpose(1, 0, 2, 3).reshape(doc["n"], -1)


def load_docs(data, limit):
    paths = sorted(Path(data).glob("doc_*.npz"))
    if limit:
        paths = paths[:limit]
    if not paths:
        raise RuntimeError(f"no training documents under {data}")
    docs = []
    for index, path in enumerate(paths):
        with np.load(path) as source:
            n = int(source["n_ctx"])
            feats = source["feats"]
            label = source[LABEL]
            meta = json.loads(str(source["meta_json"]))
            assert meta["label_kind"] == KIND, f"{path}: incompatible label definition"
            assert n % QSA_BLOCK_SIZE == 0
            assert feats.shape == (len(LINEAR_LAYERS), n, 48, len(SIGNALS))
            assert feats.dtype == np.float16
            assert label.shape == (len(FULL_LAYERS), NUM_KV_HEADS, n)
            assert label.dtype == np.float16
            assert np.isfinite(feats).all() and np.isfinite(label).all()
            assert np.all((0 <= label) & (label <= 1))
            docs.append({
                "index": index,
                "path": str(path),
                "n": n,
                "prefix": int(source["prefix_length"]),
                "feats": feats.copy(),
                "label": label.astype(np.float32),
            })
    return docs


def sample_rows(docs, fi, kv, window, limit, seed, include_all=False):
    rng = np.random.default_rng(seed + fi)
    train_x, train_y, val = [], [], []
    for doc in docs:
        x = build_x(doc, fi, window)[doc["prefix"]:]
        y = doc["label"][fi, kv, doc["prefix"]:]
        if not include_all and doc["index"] % 10 == 0:
            val.append((x, y))
            continue
        if limit and len(y) > limit:
            positions = np.sort(rng.choice(len(y), limit, replace=False))
            x, y = x[positions], y[positions]
        train_x.append(x)
        train_y.append(y)
    return np.concatenate(train_x), np.concatenate(train_y), val


def topk_metrics(model, values, device):
    output = {p: [] for p in (0.1, 0.2, 0.5)}
    coverage = {p: [] for p in output}
    model.eval()
    with torch.no_grad():
        for x, truth in values:
            prediction = model(
                torch.from_numpy(x).to(device=device, dtype=torch.float32)
            ).squeeze(-1).cpu().numpy()
            for p in output:
                k = max(1, int(round(p * len(truth))))
                predicted = np.argpartition(prediction, -k)[-k:]
                oracle = np.argpartition(truth, -k)[-k:]
                output[p].append(len(np.intersect1d(predicted, oracle)) / k)
                denominator = float(np.sort(truth)[-k:].sum())
                coverage[p].append(
                    float(truth[predicted].sum()) / max(denominator, 1e-12)
                )
    return {
        f"overlap@{p:g}": float(np.mean(output[p])) for p in output
    } | {
        f"coverage@{p:g}": float(np.mean(coverage[p])) for p in coverage
    }


class MLP(torch.nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.input = torch.nn.Linear(width, hidden)
        self.output = torch.nn.Linear(hidden, 1)

    def forward(self, values):
        return self.output(torch.nn.functional.gelu(self.input(values)))


def train_layer(x, y, val, args, fi):
    token_x = x.reshape(-1, x.shape[-1])
    mean = token_x.mean(0, dtype=np.float64).astype(np.float32)
    std = token_x.std(0, dtype=np.float64).astype(np.float32)
    std = np.maximum(std, 1e-6)
    x = (x - mean) / std
    val = [((values - mean) / std, label) for values, label in val]
    device = torch.device(args.device)
    model = MLP(x.shape[-1], args.hidden).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x_tensor = torch.from_numpy(x)
    y_tensor = torch.from_numpy(y)
    generator = torch.Generator().manual_seed(args.seed + fi)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        permutation = torch.randperm(len(x_tensor), generator=generator)
        for start in range(0, len(permutation), args.batch_size):
            index = permutation[start : start + args.batch_size]
            batch_x = x_tensor[index].to(device, non_blocking=True)
            batch_y = y_tensor[index].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            token_logits = model(batch_x).squeeze(-1)
            loss = loss_fn(token_logits, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            total += loss.detach().item() * len(index)
        print(
            f"TRAIN layer={FULL_LAYERS[fi]} epoch={epoch + 1}/{args.epochs} "
            f"loss={total / len(x_tensor):.7f}",
            flush=True,
        )
    metrics = topk_metrics(model, val, device) if val else {}
    if metrics:
        print(f"VALID layer={FULL_LAYERS[fi]} {json.dumps(metrics)}", flush=True)
    return mean, std, model, metrics


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    docs = load_docs(args.data, args.limit)
    if len(docs) < 3:
        raise RuntimeError("at least three documents are required")
    print(
        f"DATA documents={len(docs)} tokens={sum(doc['n'] for doc in docs)}",
        flush=True,
    )
    store = {}
    reports = {}
    for fi in range(len(FULL_LAYERS)):
        for kv in range(NUM_KV_HEADS):
            x_tr, y_tr, val = sample_rows(docs, fi, kv, args.window, args.tokens_per_doc, args.seed, include_all=False)
            print(f"HEAD layer={FULL_LAYERS[fi]} kv={kv} val_fit", flush=True)
            _, _, _, metrics = train_layer(x_tr, y_tr, val, args, fi)
            x_full, y_full, _ = sample_rows(docs, fi, kv, args.window, args.tokens_per_doc, args.seed, include_all=True)
            print(f"HEAD layer={FULL_LAYERS[fi]} kv={kv} full_fit", flush=True)
            mean, std, model, _ = train_layer(x_full, y_full, [], args, fi)
            prefix = f"{KIND}__full__L{fi}__kv{kv}__"
            store[prefix + "mu"] = mean
            store[prefix + "sd"] = std
            store[prefix + "W1"] = model.input.weight.detach().cpu().numpy()
            store[prefix + "b1"] = model.input.bias.detach().cpu().numpy()
            store[prefix + "W2"] = model.output.weight.detach().cpu().numpy()
            store[prefix + "b2"] = model.output.bias.detach().cpu().numpy()
            reports[f"{FULL_LAYERS[fi]}/kv{kv}"] = metrics

    with np.load(Path(args.data) / "static_layer_weights.npz") as source:
        static_weights = source["weights"].astype(np.float32)
    meta = {
        "arch": "mlp",
        "kind": KIND,
        "signals": list(SIGNALS),
        "uses_age_feats": False,
        "block_size": QSA_BLOCK_SIZE,
        "input_unit": "token",
        "selection_unit": "qsa_block_mean",
        "head_merge": "max of per-KV-head predictions for the shared QSA block list",
        "label": LABEL,
        "loss": "bce",
        "window": args.window,
        "hidden": args.hidden,
        "epochs": args.epochs,
        "tokens_per_doc": args.tokens_per_doc,
        "documents": len(docs),
        "linear_layers": LINEAR_LAYERS,
        "full_layers": FULL_LAYERS,
        "validation": reports,
        "static_layer_weights": static_weights.tolist(),
    }
    store["static_layer_weights"] = static_weights
    store["meta_json"] = np.asarray(json.dumps(meta, sort_keys=True))
    output = Path(args.out) if args.out else Path(args.data) / "block_scorer.npz"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp.npz")
    np.savez(temporary, **store)
    os.replace(temporary, output)
    print(f"QWEN38NEXT_TOKEN_SCORER_DONE path={output}", flush=True)


if __name__ == "__main__":
    main()
