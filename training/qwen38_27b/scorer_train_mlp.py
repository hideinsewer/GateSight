#!/usr/bin/env python3
"""LOSO trainer for independent per-KV-head pure-GDN (free3) BCE-MLP scorers."""
import os

TRAIN_DEVICE = os.environ.get("TRAIN_DEVICE", "cpu")
if TRAIN_DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import glob
import json
import time

import numpy as np
import torch
try:
    from scipy.stats import spearmanr as _scipy_spearmanr
except ImportError:
    _scipy_spearmanr = None


def _spearman_stat(x: np.ndarray, y: np.ndarray) -> float:
    if _scipy_spearmanr is not None:
        return float(_scipy_spearmanr(x, y).statistic)
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = x.size
    if n < 2:
        return float("nan")

    def _avg_ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        s = a[order]
        ranks = np.empty(n, dtype=np.float64)
        diff = np.empty(n + 1, dtype=bool)
        diff[0] = True
        diff[1:-1] = s[1:] != s[:-1]
        diff[-1] = True
        starts = np.flatnonzero(diff)
        for i in range(len(starts) - 1):
            lo, hi = starts[i], starts[i + 1]
            ranks[order[lo:hi]] = 0.5 * (lo + hi - 1) + 1.0
        return ranks

    rx = _avg_ranks(x) - 0.5 * (n + 1)
    ry = _avg_ranks(y) - 0.5 * (n + 1)
    denom = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / denom) if denom > 0.0 else float("nan")

torch.set_num_threads(16)

WINDOW = int(os.environ.get("WINDOW", "6"))
COLS, SIGNALS, KIND = [0, 1, 2], ["beta", "g", "vnorm"], "free3"
KFRAC, EPS, RIDGE_LAMBDA = [0.05, 0.10, 0.20], 1e-9, 3e4
_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.normpath(os.path.join(_HERE, "..", ".."))
_OUT = os.path.join(_REPO, "results", "qwen38_27b_training")
DIR = os.path.normpath(os.environ.get("FT_DIR", os.path.join(_OUT, "recordings")))
LABEL_DIR = os.path.normpath(os.environ.get("LABEL_DIR", os.path.join(_OUT, "labels")))
LABEL_KEY = os.environ.get("LABEL_KEY", "label_umax")
HIDDEN = int(os.environ.get("MLP_HIDDEN", "64"))
LR = float(os.environ.get("MLP_LR", "2e-3"))
EPOCHS = int(os.environ.get("MLP_EPOCHS", "12"))
SEED = int(os.environ.get("SEED", "0"))
TRAIN_TOKENS_PER_DOC = int(os.environ.get("TRAIN_TOKENS_PER_DOC", "500"))
BATCH_DOCS = 8
WEIGHT_DECAY, GRAD_CLIP = 1e-2, 1.0
LIN, FULL = None, None


def prev_layers(fi):
    return [j for j, layer in enumerate(LIN) if layer < FULL[fi]][-WINDOW:]


def build_X(d, fi, cols=COLS):
    raw = d["feats"][prev_layers(fi)][..., cols].astype(np.float32)
    if cols == [0, 1, 2]:
        raw = np.stack(
            (
                np.clip(raw[..., 0], 0.0, 1.0),
                np.minimum(raw[..., 1], 0.0),
                np.maximum(raw[..., 2], 0.0),
            ),
            axis=-1,
        )
    return raw.transpose(1, 0, 2, 3).reshape(d["n"], -1)


def sample_positions(lengths, limit=TRAIN_TOKENS_PER_DOC):
    rng = np.random.default_rng(SEED)
    return [None if not limit or n <= limit else np.sort(rng.choice(n, limit, replace=False))
            for n in lengths]


def load_docs():
    global LIN, FULL
    files = sorted(glob.glob(os.path.join(DIR, "doc_*.npz")))
    if not files:
        raise RuntimeError(f"no doc_*.npz under {DIR}")
    label_files = sorted(glob.glob(os.path.join(LABEL_DIR, "doc_*.npz")))
    if len(label_files) != len(files):
        raise RuntimeError(f"label/feature count mismatch: {len(label_files)} vs {len(files)}")
    docs = []
    required = {"feats", "linear_layers", "full_layers", "n_ctx", "subset", "doc_id"}
    for di, path in enumerate(files):
        with np.load(path) as z:
            missing = required - set(z.files)
            if missing:
                raise RuntimeError(f"{path} missing keys {sorted(missing)}")
            n, subset, doc_id = int(z["n_ctx"]), str(z["subset"]), str(z["doc_id"])
            feats = z["feats"]
            lin = tuple(int(x) for x in z["linear_layers"])
            full = tuple(int(x) for x in z["full_layers"])
            if feats.shape != (48, n, 48, len(SIGNALS)) or feats.dtype != np.float16:
                raise RuntimeError(f"{path}: feats {feats.shape} {feats.dtype}")
            if len(lin) != 48 or len(full) != 16:
                raise RuntimeError(f"{path}: layer maps have lengths {len(lin)}, {len(full)}")
            label_path = label_files[di]
            with np.load(label_path) as label_z:
                label_required = {LABEL_KEY, "n_ctx", "doc_id"}
                missing = label_required - set(label_z.files)
                if missing:
                    raise RuntimeError(f"{label_path} missing keys {sorted(missing)}")
                subset_key = "source" if "source" in label_z.files else "subset"
                identity = (int(label_z["n_ctx"]), str(label_z[subset_key]), str(label_z["doc_id"]))
                if identity != (n, subset, doc_id):
                    raise RuntimeError(
                        f"alignment mismatch: {path} has {(n, subset, doc_id)}, "
                        f"{label_path} has {identity}"
                    )
                label = label_z[LABEL_KEY]
                if label.shape != (16, 4, n) or label.dtype != np.float16:
                    raise RuntimeError(f"{label_path}: {LABEL_KEY} {label.shape} {label.dtype}")
                label = label.astype(np.float32)
            if not np.isfinite(feats).all() or not np.isfinite(label).all() or (label < 0).any():
                raise RuntimeError(f"{path}: non-finite feature/label or negative label")
            docs.append(dict(
                subset=subset, feats=np.ascontiguousarray(feats[:, :, :, COLS]), label=label.copy(),
                lin=lin, full=full, n=n, file=os.path.basename(path),
            ))
        if (di + 1) % 40 == 0:
            print(f"loaded {di + 1}/{len(files)} documents", flush=True)
    LIN, FULL = docs[0]["lin"], docs[0]["full"]
    if any(d["lin"] != LIN or d["full"] != FULL for d in docs):
        raise RuntimeError("layer maps differ across documents")
    subsets = sorted({d["subset"] for d in docs})
    if len(subsets) < 2:
        raise RuntimeError(f"need at least 2 subsets for leave-one-subset-out, found {subsets}")
    counts = [(s, sum(d["subset"] == s for d in docs)) for s in subsets]
    dims = [len(prev_layers(fi)) * 48 * len(COLS) for fi in range(len(FULL))]
    if WINDOW == 6 and dims != [432] + [864] * 15:
        raise RuntimeError(f"unexpected pure-GDN free3 dimensions {dims}")
    print(f"{len(docs)} docs, subsets {counts}, {sum(d['n'] for d in docs)} tokens", flush=True)
    print(f"full layers {list(FULL)}; dims {dims}; loss=bce", flush=True)
    return docs, subsets


class PerHeadMLP(torch.nn.Module):
    def __init__(self, d_in):
        super().__init__()
        heads = []
        for kv in range(4):
            torch.manual_seed(SEED + kv)
            heads.append(torch.nn.Sequential(
                torch.nn.Linear(d_in, HIDDEN),
                torch.nn.GELU(),
                torch.nn.Linear(HIDDEN, 1),
            ))
        self.heads = torch.nn.ModuleList(heads)

    def forward(self, x):
        return torch.sigmoid(torch.cat([head(x) for head in self.heads], 1))


def bce_target(label):
    y = torch.from_numpy(label.T.copy())
    return y / y.amax(0).clamp_min(EPS)


def selected_rows(x, slices, positions, indices):
    for i in indices:
        yield x[slices[i]] if positions[i] is None else x[slices[i]].index_select(0, positions[i])


def feature_stats(x, slices, positions, indices):
    """Per-feature mean and unbiased standard deviation accumulated per document in float64."""
    count, total = 0, None
    for rows in selected_rows(x, slices, positions, indices):
        rows = rows.double()
        count += rows.shape[0]
        total = rows.sum(0) if total is None else total + rows.sum(0)
    mu = total / count
    squares = None
    for rows in selected_rows(x, slices, positions, indices):
        centred = rows.double() - mu
        centred = (centred * centred).sum(0)
        squares = centred if squares is None else squares + centred
    sd = torch.sqrt(squares / max(count - 1, 1))
    return mu.float(), sd.float()


def fit_mlp(x, targets, slices, target_slices, positions, indices, d_in, tag):
    mu, sd = feature_stats(x, slices, positions, indices)
    sd = sd + 1e-6
    model = PerHeadMLP(d_in).to(TRAIN_DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS):
        order = rng.permutation(indices)
        epoch_loss = []
        for start in range(0, len(order), BATCH_DOCS):
            batch = order[start:start + BATCH_DOCS].tolist()
            rows = [x[slices[i]] if positions[i] is None
                    else x[slices[i]].index_select(0, positions[i]) for i in batch]
            lengths = [row.shape[0] for row in rows]
            pred = model((torch.cat(rows) - mu) / sd).split(lengths)
            group_losses = [
                torch.nn.functional.binary_cross_entropy(
                    scores.clamp(1e-6, 1 - 1e-6), targets[target_slices[i]], reduction="none",
                ).mean(-1).sum(-1)
                for scores, i in zip(pred, batch)
            ]
            loss = torch.stack(group_losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            epoch_loss.append(float(loss.detach()))
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == EPOCHS:
            print(f"    {tag} epoch {epoch + 1:02d}/{EPOCHS}: loss {np.mean(epoch_loss):.6f}", flush=True)
    return dict(model=model.eval(), mu=mu.cpu().numpy(), sd=sd.cpu().numpy(), mu_t=mu, sd_t=sd)


def predict_mlp(fit, x):
    with torch.no_grad():
        return fit["model"]((x - fit["mu_t"]) / fit["sd_t"]).cpu().numpy()


def fit_ridge(Xs, Ys, indices):
    x = torch.tensor(np.concatenate([Xs[i] for i in indices]), dtype=torch.float64)
    y = torch.tensor(np.concatenate([Ys[i] for i in indices]), dtype=torch.float64)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    xn = (x - mu) / sd
    a = xn.T @ xn + RIDGE_LAMBDA * torch.eye(xn.shape[1], dtype=torch.float64)
    w = torch.linalg.solve(a, xn.T @ (y - y.mean(0)))
    return dict(
        mu=mu.float().numpy(), sd=sd.float().numpy(),
        W=w.float().numpy(), b=y.mean(0).float().numpy(),
    )


def predict_ridge(fit, x):
    return (x - fit["mu"]) / fit["sd"] @ fit["W"] + fit["b"]


def doc_metrics(pred, label):
    rho, top1 = [], []
    overlap = {k: [] for k in KFRAC}
    coverage = {k: [] for k in KFRAC}
    n = pred.shape[0]
    for kv in range(4):
        scores, truth = pred[:, kv], label[kv]
        rho.append(_spearman_stat(scores, truth))
        pred_order, true_order = np.argsort(-scores), np.argsort(-truth)
        rank = np.empty(n, dtype=np.int64)
        rank[pred_order] = np.arange(n)
        top1.append(float(rank[int(np.argmax(truth))] / max(n - 1, 1)))
        for frac in KFRAC:
            k = min(n, max(4, int(frac * n)))
            overlap[frac].append(float(np.intersect1d(pred_order[:k], true_order[:k]).size / k))
            denom = float(truth[true_order[:k]].sum())
            coverage[frac].append(float(truth[pred_order[:k]].sum() / denom) if denom > 0 else np.nan)
    out = {"rho": float(np.nanmean(rho)), "_top1": top1}
    out.update({f"overlap@{k:.2f}": float(np.mean(overlap[k])) for k in KFRAC})
    out.update({f"cov@{k:.2f}": float(np.nanmean(coverage[k])) for k in KFRAC})
    return out


def aggregate(rows):
    top1 = [v for r in rows for v in r["_top1"]]
    out = {
        "n_docs": len(rows),
        "rho": float(np.nanmean([r["rho"] for r in rows])),
        "top1_rank_median": float(np.median(top1)),
        "top1_rank_p95": float(np.percentile(top1, 95)),
    }
    for k in KFRAC:
        out[f"overlap@{k:.2f}"] = float(np.mean([r[f"overlap@{k:.2f}"] for r in rows]))
        out[f"cov@{k:.2f}"] = float(np.nanmean([r[f"cov@{k:.2f}"] for r in rows]))
    return out


def average_layers(layers, method):
    keys = [k for k in layers[str(FULL[0])][method] if k != "n_docs"]
    out = {"n_docs": layers[str(FULL[0])][method]["n_docs"]}
    for k in keys:
        out[k] = float(np.mean([layers[str(layer)][method][k] for layer in FULL]))
    return out


def save_mlp(store, fit, split, fi):
    for kv, head in enumerate(fit["model"].heads):
        prefix = f"{KIND}__{split}__L{fi}__kv{kv}__"
        arrays = dict(
            mu=fit["mu"], sd=fit["sd"],
            W1=head[0].weight.detach().cpu().numpy(), b1=head[0].bias.detach().cpu().numpy(),
            W2=head[2].weight.detach().cpu().numpy(), b2=head[2].bias.detach().cpu().numpy(),
        )
        for name, value in arrays.items():
            store[prefix + name] = np.asarray(value, dtype=np.float32).copy()


def print_table(layers, average):
    print("\nRIDGE VS MLP LOSO METRICS (each cell ridge/mlp)", flush=True)
    print("overlap is primary; percentages shown for overlap and coverage", flush=True)
    print(
        f"{'layer':>5} | {'ov@05 R/M':>13} {'ov@10 R/M':>13} {'ov@20 R/M':>13} | "
        f"{'rho R/M':>15} | {'cov@05 R/M':>13} {'cov@10 R/M':>13} {'cov@20 R/M':>13} | "
        f"{'top1 med R/M':>15} {'top1 p95 R/M':>15}",
        flush=True,
    )
    print("-" * 151, flush=True)
    for label, row in [(str(layer), layers[str(layer)]) for layer in FULL] + [("avg", average)]:
        r, m = row["ridge"], row["mlp"]
        pct = lambda key: f"{100*r[key]:5.1f}/{100*m[key]:5.1f}"
        num = lambda key: f"{r[key]:+.4f}/{m[key]:+.4f}"
        rank = lambda key: f"{r[key]:.4f}/{m[key]:.4f}"
        print(
            f"{label:>5} | {pct('overlap@0.05'):>13} {pct('overlap@0.10'):>13} {pct('overlap@0.20'):>13} | "
            f"{num('rho'):>15} | {pct('cov@0.05'):>13} {pct('cov@0.10'):>13} {pct('cov@0.20'):>13} | "
            f"{rank('top1_rank_median'):>15} {rank('top1_rank_p95'):>15}",
            flush=True,
        )


def report_path(out):
    stem = os.path.splitext(os.path.basename(out))[0]
    suffix = stem[len("mlp_scorers"):] if stem.startswith("mlp_scorers") else "_" + stem
    return os.path.join(os.path.dirname(out), "mlp_train_report" + suffix + ".json")


def self_check():
    global LIN, FULL
    LIN, FULL = tuple(i for i in range(64) if i % 4 != 3), tuple(range(3, 64, 4))
    dummy_doc = {"n": 5, "feats": np.zeros((48, 5, 48, 3), dtype=np.float16)}
    assert build_X(dummy_doc, 0).shape == (5, 432)
    assert build_X(dummy_doc, 1).shape == (5, 864)
    target = bce_target(np.arange(28, dtype=np.float32).reshape(4, 7))
    assert target.shape == (7, 4) and torch.all((target >= 0) & (target <= 1))
    assert torch.count_nonzero(bce_target(np.zeros((4, 7), dtype=np.float32))) == 0
    truth = np.arange(28, dtype=np.float32).reshape(4, 7)
    metric = doc_metrics(truth.T, truth)
    assert metric["rho"] == 1.0 and all(metric[f"overlap@{k:.2f}"] == 1.0 for k in KFRAC)
    assert np.median(metric["_top1"]) == 0.0
    x = torch.arange(35, dtype=torch.float32).reshape(7, 5)
    mu, sd = feature_stats(x, [slice(0, 7)], [None], [0])
    xn = (x - mu) / (sd + 1e-6)
    model = PerHeadMLP(5)
    assert len({head[0].weight.data_ptr() for head in model.heads}) == 4
    out = model(xn)
    assert out.shape == (7, 4) and torch.all((out > 0) & (out < 1))
    sampled = sample_positions([5, 2], 3)
    sampled_again = sample_positions([5, 2], 3)
    assert np.array_equal(sampled[0], sampled_again[0]) and sampled[1] is None
    print("self-check passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(DIR, "mlp_scorers_umax.npz"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if TRAIN_DEVICE not in {"cpu", "cuda"}:
        raise ValueError("TRAIN_DEVICE must be cpu or cuda")
    if TRAIN_DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("TRAIN_DEVICE=cuda but CUDA is unavailable")
    if TRAIN_TOKENS_PER_DOC < 0 or HIDDEN < 1 or LR <= 0 or EPOCHS < 1 or WINDOW < 1:
        raise ValueError("invalid scorer hyper-parameter")
    if args.self_check:
        self_check()
        return

    out = os.path.abspath(args.out)
    if os.path.dirname(out) != os.path.abspath(DIR):
        raise ValueError(f"--out must be directly under FT_DIR ({DIR})")
    t0 = time.time()
    docs, subsets = load_docs()
    store, layers = {}, {}
    positions_np = sample_positions([d["n"] for d in docs])
    training_rows_available = sum(d["n"] for d in docs)
    training_rows_used = sum(d["n"] if pos is None else len(pos)
                             for d, pos in zip(docs, positions_np))
    print(
        f"TRAIN_DEVICE={TRAIN_DEVICE}; TRAIN_TOKENS_PER_DOC={TRAIN_TOKENS_PER_DOC}; "
        f"training rows {training_rows_used:,}/{training_rows_available:,}", flush=True,
    )
    dims = [len(prev_layers(fi)) * 48 * len(COLS) for fi in range(len(FULL))]
    parameter_count = sum(
        sum(p.numel() for p in PerHeadMLP(d_in).parameters())
        for d_in in dims
    )
    print(f"mlp/bce parameters across {len(FULL)} layers: {parameter_count:,}", flush=True)

    layer_wall_seconds, layer_peak_gpu_memory_bytes = {}, {}
    for fi, layer in enumerate(FULL):
        layer_t0 = time.time()
        if TRAIN_DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        Xs = [build_X(d, fi, COLS) for d in docs]
        Ls = [d["label"][fi] for d in docs]
        train_Xs = [x if pos is None else x[pos] for x, pos in zip(Xs, positions_np)]
        train_Ls = [label if pos is None else label[:, pos] for label, pos in zip(Ls, positions_np)]
        Ys = [np.sqrt(np.clip(label.T, 0, None)) for label in train_Ls]

        offsets = np.cumsum([0] + [d["n"] for d in docs])
        target_offsets = np.cumsum([0] + [x.shape[0] for x in train_Xs])
        slices = [slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(docs))]
        target_slices = [slice(int(target_offsets[i]), int(target_offsets[i + 1]))
                         for i in range(len(docs))]
        x_dev = torch.from_numpy(np.concatenate(Xs)).to(TRAIN_DEVICE, dtype=torch.float32)
        targets_dev = torch.cat([bce_target(label) for label in train_Ls]).to(TRAIN_DEVICE)
        positions = [None if pos is None else torch.from_numpy(pos).to(TRAIN_DEVICE)
                     for pos in positions_np]

        ridge_rows, mlp_rows = [], []
        fold_report = {}
        for subset in subsets:
            train = [i for i, d in enumerate(docs) if d["subset"] != subset]
            test = [i for i, d in enumerate(docs) if d["subset"] == subset]
            print(f"L{layer} fold {subset}: ridge", flush=True)
            ridge = fit_ridge(train_Xs, Ys, train)
            print(f"L{layer} fold {subset}: mlp", flush=True)
            mlp = fit_mlp(
                x_dev, targets_dev, slices, target_slices, positions,
                train, dims[fi], f"L{layer} {subset}",
            )
            save_mlp(store, mlp, f"fold-{subset}", fi)
            fold_ridge, fold_mlp = [], []
            for i in test:
                rm = doc_metrics(predict_ridge(ridge, Xs[i]), Ls[i])
                mm = doc_metrics(predict_mlp(mlp, x_dev[slices[i]]), Ls[i])
                ridge_rows.append(rm)
                mlp_rows.append(mm)
                fold_ridge.append(rm)
                fold_mlp.append(mm)
            fold_report[subset] = {"ridge": aggregate(fold_ridge), "mlp": aggregate(fold_mlp)}
            del ridge, mlp

        print(f"L{layer} full fit", flush=True)
        full_fit = fit_mlp(
            x_dev, targets_dev, slices, target_slices, positions,
            list(range(len(docs))), dims[fi], f"L{layer} full",
        )
        save_mlp(store, full_fit, "full", fi)
        layers[str(layer)] = {
            "ridge": aggregate(ridge_rows),
            "mlp": aggregate(mlp_rows),
            "folds": fold_report,
        }
        if TRAIN_DEVICE == "cuda":
            torch.cuda.synchronize()
        layer_elapsed = time.time() - layer_t0
        layer_peak = torch.cuda.max_memory_allocated() if TRAIN_DEVICE == "cuda" else 0
        layer_wall_seconds[str(layer)] = layer_elapsed
        layer_peak_gpu_memory_bytes[str(layer)] = layer_peak
        print(
            f"L{layer} done in {layer_elapsed:.1f}s"
            + (f", peak GPU {layer_peak / 2**20:.1f} MiB" if TRAIN_DEVICE == "cuda" else "") + ": "
            f"overlap@0.10 ridge/mlp "
            f"{100*layers[str(layer)]['ridge']['overlap@0.10']:.1f}/"
            f"{100*layers[str(layer)]['mlp']['overlap@0.10']:.1f}%",
            flush=True,
        )
        del Xs, Ls, train_Xs, train_Ls, Ys, full_fit, x_dev, targets_dev, positions
        if TRAIN_DEVICE == "cuda":
            torch.cuda.empty_cache()

    average = {
        "ridge": average_layers(layers, "ridge"),
        "mlp": average_layers(layers, "mlp"),
    }
    print_table(layers, average)
    elapsed = time.time() - t0
    peak_gpu_memory_bytes = max(layer_peak_gpu_memory_bytes.values(), default=0)
    meta = {
        "kind": KIND,
        "arch": "mlp",
        "model": "four independent standardize -> Linear(d_in,H) -> GELU -> Linear(H,1) models per full layer",
        "hidden": HIDDEN, "loss": "bce", "target_eps": EPS,
        "parameter_count": parameter_count,
        "bce_target": "raw label divided by its maximum independently within each document/layer/KV-head group; zero maximum maps to all zeros",
        "optimizer": "AdamW", "learning_rate": LR, "weight_decay": WEIGHT_DECAY,
        "epochs": EPOCHS, "gradient_clip_norm": GRAD_CLIP, "batch_documents": BATCH_DOCS,
        "seed": SEED, "torch_threads": 16, "device": TRAIN_DEVICE,
        "train_device": TRAIN_DEVICE, "train_tokens_per_doc": TRAIN_TOKENS_PER_DOC,
        "training_rows_used": training_rows_used,
        "training_rows_available": training_rows_available,
        "evaluation_rows_per_layer": training_rows_available,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "layer_peak_gpu_memory_bytes": layer_peak_gpu_memory_bytes,
        "wall_seconds": elapsed, "layer_wall_seconds": layer_wall_seconds,
        "window": WINDOW,
        "uses_age_feats": False,
        "cols": COLS, "signals": [SIGNALS[i] for i in COLS],
        "feature_dir": os.path.relpath(DIR, _REPO),
        "label_dir": os.path.relpath(LABEL_DIR, _REPO),
        "label_key": LABEL_KEY,
        "linear_layers": list(LIN), "full_layers": list(FULL), "subsets": subsets,
    }
    store["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    np.savez(out, **store)
    report = {
        "meta": meta, "layers": layers, "average": average,
        "parameter_count": parameter_count,
        "train_device": TRAIN_DEVICE, "train_tokens_per_doc": TRAIN_TOKENS_PER_DOC,
        "training_rows_used": training_rows_used,
        "training_rows_available": training_rows_available,
        "evaluation_rows_per_layer": training_rows_available,
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "layer_peak_gpu_memory_bytes": layer_peak_gpu_memory_bytes,
        "layer_wall_seconds": layer_wall_seconds,
        "wall_seconds": elapsed, "output": os.path.relpath(out, _REPO), "npz_key_count": len(store),
    }
    report_file = report_path(out)
    with open(report_file, "w") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    example = f"{KIND}__full__L0__kv0__W1"
    print(f"\nsaved {len(store)} keys -> {out}", flush=True)
    print(f"example {example} shape={store[example].shape}; report -> {report_file}", flush=True)
    print(f"wall-clock {elapsed:.1f}s ({elapsed/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
