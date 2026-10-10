#!/usr/bin/env python3
"""LOSO trainer for independent per-KV-head free3_age MLP scorers."""
import os
TRAIN_DEVICE = os.environ.get("TRAIN_DEVICE", "cpu")
if TRAIN_DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import glob
import json
import math
import time

import numpy as np
import torch
from scipy.stats import spearmanr

torch.set_num_threads(16)

GQA, RECENT = 6, 64
WINDOW = int(os.environ.get("WINDOW", "6"))   # GDN layers read below each attention layer (all of them where fewer precede it); 6 ships
COLS, SIGNALS, KIND = [0, 1, 2], ["beta", "g", "vnorm"], "free3_age"   # recorder layout: 3 free signals
KFRAC, EPS, RIDGE_LAMBDA = [0.05, 0.10, 0.20], 1e-9, 3e4
_REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
_OUT = os.path.join(_REPO, "results", "qwen38_27b_training")
DIR = os.path.normpath(os.environ.get("FT_DIR", os.path.join(_OUT, "recordings")))
LABEL_DIR = os.path.normpath(os.environ.get("LABEL_DIR", os.path.join(_OUT, "labels")))
LABEL_KEY = os.environ.get("LABEL_KEY", "label_umax")
HIDDEN = int(os.environ.get("MLP_HIDDEN", "64"))
TAU = float(os.environ.get("RANK_TAU", "2.0"))
LR = float(os.environ.get("MLP_LR", "2e-3"))
EPOCHS = int(os.environ.get("MLP_EPOCHS", "12"))
SEED = int(os.environ.get("SEED", "0"))
TRAIN_TOKENS_PER_DOC = int(os.environ.get("TRAIN_TOKENS_PER_DOC", "500"))
LOSS = os.environ.get("LOSS", "bce")
ARCH = os.environ.get("ARCH", "mlp")
GATE_DIM = int(os.environ.get("GATE_DIM", "16"))
GATE_SINK = int(os.environ.get("GATE_SINK", "16"))
BATCH_DOCS = 8
WEIGHT_DECAY, GRAD_CLIP = 1e-2, 1.0
EXPECTED_SUBSETS = {"DROP-Wiki", "DuoRC-Movie", "PubMedQA-Bio", "Nemotron-CC-Diverse-QA"}
LIN, FULL = None, None


def kv_label(lab):
    return lab.reshape(4, GQA, -1).mean(1)


def layer_label(d, fi):
    return d["label"][fi] if LABEL_DIR else kv_label(d["label"][fi])


def age_feats(n):
    pos = np.arange(n, dtype=np.float32)
    return np.stack([pos / n, (n - pos) / n, np.log1p(n - pos) / np.log1p(n)], 1)


def prev_layers(fi):
    return [j for j, layer in enumerate(LIN) if layer < FULL[fi]][-WINDOW:]


def build_X(d, fi, cols=COLS, age=True):
    parts = []
    if cols:
        # feats already hold only the COLS signals, stored as float16 (see load_docs)
        parts.append(d["feats"][prev_layers(fi)].transpose(1, 0, 2, 3)
                     .reshape(d["n"], -1).astype(np.float32))
    if age:
        parts.append(age_feats(d["n"]))
    return np.concatenate(parts, 1)


def sample_positions(lengths, limit=TRAIN_TOKENS_PER_DOC):
    rng = np.random.default_rng(SEED)
    return [None if not limit or n <= limit else np.sort(rng.choice(n, limit, replace=False))
            for n in lengths]


def load_docs():
    global LIN, FULL
    files = sorted(glob.glob(os.path.join(DIR, "doc_*.npz")))
    if not files:
        raise RuntimeError(f"no doc_*.npz under {DIR}")
    label_files = sorted(glob.glob(os.path.join(LABEL_DIR, "doc_*.npz"))) if LABEL_DIR else []
    if LABEL_DIR and len(label_files) != len(files):
        raise RuntimeError(f"label/feature count mismatch: {len(label_files)} vs {len(files)}")
    docs = []
    required = {"feats", "linear_layers", "full_layers", "n_ctx", "subset"}
    required.add("doc_id" if LABEL_DIR else "label_qh")
    for di, path in enumerate(files):
        with np.load(path) as z:
            missing = required - set(z.files)
            if missing:
                raise RuntimeError(f"{path} missing keys {sorted(missing)}")
            n, subset = int(z["n_ctx"]), str(z["subset"])
            feats = z["feats"]
            lin = tuple(int(x) for x in z["linear_layers"])
            full = tuple(int(x) for x in z["full_layers"])
            if feats.shape != (48, n, 48, len(SIGNALS)) or feats.dtype != np.float16:
                raise RuntimeError(f"{path}: feats {feats.shape} {feats.dtype}")
            if len(lin) != 48 or len(full) != 16:
                raise RuntimeError(f"{path}: layer maps have lengths {len(lin)}, {len(full)}")
            if LABEL_DIR:
                doc_id = str(z["doc_id"])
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
            else:
                label = z["label_qh"]
                if label.shape != (16, 24, n) or label.dtype != np.float32:
                    raise RuntimeError(f"{path}: label_qh {label.shape} {label.dtype}")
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
    _want = os.environ.get("EXPECT_SUBSETS", "")
    if _want:
        if set(subsets) != set(x for x in _want.split(",") if x):
            raise RuntimeError(f"EXPECT_SUBSETS mismatch: found {subsets}")
    elif len(subsets) < 2:
        raise RuntimeError(f"need at least 2 subsets for leave-one-subset-out, found {subsets}")
    counts = [(s, sum(d["subset"] == s for d in docs)) for s in subsets]
    dims = [len(prev_layers(fi)) * 48 * len(COLS) + 3 for fi in range(len(FULL))]
    if WINDOW == 6 and dims != [435] + [867] * 15:
        raise RuntimeError(f"unexpected free3_age dimensions {dims}")
    if LABEL_DIR:
        raw = np.concatenate([d["label"].ravel() for d in docs])
        raw_stats = (float(raw.min()), float(np.median(raw)), float(raw.max()))
        zero_fraction = float(np.mean(raw == 0))
        del raw
        normalised = np.concatenate([
            (d["label"] / np.maximum(d["label"].max(2, keepdims=True), EPS)).ravel()
            for d in docs
        ])
        norm_stats = (float(normalised.min()), float(np.median(normalised)), float(normalised.max()))
        del normalised
        spans = np.isclose(norm_stats[0], 0) and np.isclose(norm_stats[2], 1)
        print(f"LABEL_DIR={LABEL_DIR}; LABEL_KEY={LABEL_KEY}", flush=True)
        print(
            f"distribution raw min/median/max={raw_stats[0]:.8g}/{raw_stats[1]:.8g}/{raw_stats[2]:.8g}; "
            f"exact-zero fraction={zero_fraction:.8f}", flush=True
        )
        print(
            f"distribution max-normalised min/median/max={norm_stats[0]:.8g}/{norm_stats[1]:.8g}/{norm_stats[2]:.8g}; "
            + ("target spans [0,1]" if spans else "target does not span [0,1] and is squashed into a narrower band"),
            flush=True,
        )
    print(f"{len(docs)} docs, subsets {counts}, {sum(d['n'] for d in docs)} tokens", flush=True)
    if ARCH != "mlp":
        print(f"ARCH={ARCH}", flush=True)
    print(f"full layers {list(FULL)}; dims {dims}; LOSS={LOSS}", flush=True)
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
        score = torch.cat([head(x) for head in self.heads], 1)
        return torch.sigmoid(score) if LOSS == "bce" else score


class RMSNorm(torch.nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


class FastKVzipGate(torch.nn.Module):
    def __init__(self, d_in):
        super().__init__()
        torch.manual_seed(SEED)
        self.output_dim = GATE_DIM
        self.nhead = 4
        self.ngroup = GQA
        self.q_proj = torch.nn.Linear(d_in, self.nhead * self.ngroup * self.output_dim, bias=True)
        self.k_proj = torch.nn.Linear(d_in, self.nhead * self.output_dim, bias=False)
        self.q_norm = RMSNorm(self.output_dim)
        self.k_norm = RMSNorm(self.output_dim)
        self.b = torch.nn.Parameter(torch.zeros(self.nhead, 1, self.ngroup))
        self.k_base = torch.nn.Parameter(
            torch.zeros(self.nhead, 1, GATE_SINK, self.output_dim)
        )
        self.d = math.sqrt(self.output_dim)

    def forward(self, hidden_states):
        nseq = hidden_states.shape[0]
        hidden_shape = (nseq, self.nhead, -1, self.output_dim)
        queries = self.q_norm(self.q_proj(hidden_states).view(hidden_shape))
        keys = self.k_norm(self.k_proj(hidden_states).view(hidden_shape))
        queries = queries.transpose(0, 1).transpose(-1, -2)
        keys = keys.transpose(0, 1)
        logit = torch.matmul(keys, queries) / self.d + self.b.unsqueeze(2)
        logit_base = torch.matmul(self.k_base, queries) / self.d
        score = 1 / (1 + torch.exp(logit_base - logit).sum(2, keepdim=True))
        return score.mean(-1).squeeze(-1).transpose(0, 1)


def make_model(d_in):
    return PerHeadMLP(d_in) if ARCH == "mlp" else FastKVzipGate(d_in)


def input_stats(Xs, indices):
    x = torch.tensor(np.concatenate([Xs[i] for i in indices]), dtype=torch.float32)
    mu, sd = x.mean(0), x.std(0) + 1e-6
    return mu.numpy(), sd.numpy()


def loss_target(label):
    y = torch.from_numpy(label.T.copy())
    if LOSS == "listwise":
        return torch.softmax(torch.log(y + EPS) / TAU, dim=0)
    if LOSS == "bce":
        # Per-group monotone scaling cannot change our within-KV-head top-k selection.
        return y / y.amax(0).clamp_min(EPS)
    y = torch.sqrt(y)
    return (y - y.mean(0)) / (y.std(0) + EPS)


def fit_mlp(Xs, Ls, indices, tag):
    mu, sd = input_stats(Xs, indices)
    mu_t, sd_t = torch.from_numpy(mu), torch.from_numpy(sd)
    xn = {i: (torch.tensor(Xs[i], dtype=torch.float32) - mu_t) / sd_t
          for i in indices}
    targets = {i: loss_target(Ls[i]) for i in indices}
    model = make_model(Xs[indices[0]].shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    rng = np.random.default_rng(SEED)
    for epoch in range(EPOCHS):
        order = rng.permutation(indices)
        epoch_loss = []
        for start in range(0, len(order), BATCH_DOCS):
            batch = order[start:start + BATCH_DOCS].tolist()
            lengths = [Xs[i].shape[0] for i in batch]
            pred = model(torch.cat([xn[i] for i in batch])).split(lengths)
            group_losses = []
            for scores, i in zip(pred, batch):
                if LOSS == "listwise":
                    group_losses.append(-(targets[i] * torch.log_softmax(scores, dim=0)).sum(0).mean())
                elif LOSS == "bce":
                    group_losses.append(torch.nn.functional.binary_cross_entropy(
                        scores.clamp(1e-6, 1 - 1e-6),
                        targets[i],
                        reduction="none",
                    ).mean(-1).sum(-1))
                else:
                    group_losses.append(torch.square(scores - targets[i]).mean(0).mean())
            loss = torch.stack(group_losses).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            epoch_loss.append(float(loss.detach()))
        if epoch == 0 or (epoch + 1) % 4 == 0 or epoch + 1 == EPOCHS:
            print(f"    {tag} epoch {epoch + 1:02d}/{EPOCHS}: loss {np.mean(epoch_loss):.6f}", flush=True)
    return dict(model=model.eval(), mu=mu, sd=sd)


def selected_rows(x, slices, positions, indices):
    """The training rows of the listed documents, one document at a time."""
    for i in indices:
        yield x[slices[i]] if positions[i] is None else x[slices[i]].index_select(0, positions[i])


def feature_stats(x, slices, positions, indices):
    """Per-feature mean and unbiased standard deviation of the training rows, accumulated document
    by document in float64. Concatenating the rows and calling std() kept two extra copies of the
    training matrix on the GPU next to x, which at 1,731 input features exceeds a 32 GB card."""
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
    sd = torch.sqrt(squares / (count - 1))
    return mu.float(), sd.float()


def fit_mlp_cuda(x, targets, slices, target_slices, positions, indices, d_in, tag):
    mu, sd = feature_stats(x, slices, positions, indices)
    sd = sd + 1e-6
    model = make_model(d_in).to(TRAIN_DEVICE)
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
            group_losses = []
            for scores, i in zip(pred, batch):
                target = targets[target_slices[i]]
                if LOSS == "listwise":
                    group_losses.append(-(target * torch.log_softmax(scores, dim=0)).sum(0).mean())
                elif LOSS == "bce":
                    group_losses.append(torch.nn.functional.binary_cross_entropy(
                        scores.clamp(1e-6, 1 - 1e-6), target, reduction="none",
                    ).mean(-1).sum(-1))
                else:
                    group_losses.append(torch.square(scores - target).mean(0).mean())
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
        xn = ((torch.tensor(x, dtype=torch.float32) - torch.from_numpy(fit["mu"])) /
              torch.from_numpy(fit["sd"]))
        return fit["model"](xn).numpy()


def predict_mlp_cuda(fit, x):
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
        rho.append(spearmanr(scores, truth).statistic)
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
    out = {"rho": float(np.nanmean([r["rho"] for r in rows]))}
    for prefix in ("overlap", "cov"):
        for frac in KFRAC:
            key = f"{prefix}@{frac:.2f}"
            out[key] = float(np.nanmean([r[key] for r in rows]))
    top1 = np.concatenate([r["_top1"] for r in rows])
    out["top1_rank_median"] = float(np.median(top1))
    out["top1_rank_p95"] = float(np.quantile(top1, 0.95))
    return out


def average_layers(layers, model):
    keys = ["rho"] + [f"overlap@{k:.2f}" for k in KFRAC] + [f"cov@{k:.2f}" for k in KFRAC]
    keys += ["top1_rank_median", "top1_rank_p95"]
    return {key: float(np.mean([layers[str(layer)][model][key] for layer in FULL])) for key in keys}


def save_mlp(store, fit, split, fi):
    if ARCH == "gate":
        prefix = f"{KIND}__{split}__L{fi}__"
        arrays = {"mu": fit["mu"], "sd": fit["sd"]}
        arrays.update(fit["model"].state_dict())
        for name, value in arrays.items():
            if torch.is_tensor(value):
                value = value.detach().cpu().numpy()
            store[prefix + name.replace(".", "_")] = np.asarray(value, dtype=np.float32).copy()
        return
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
    print(f"\nRIDGE VS {ARCH.upper()} LOSO METRICS (each cell ridge/{ARCH})", flush=True)
    print("overlap is primary; percentages shown for overlap and coverage", flush=True)
    letter = ARCH[0].upper()
    print(
        f"{'layer':>5} | {f'ov@05 R/{letter}':>13} {f'ov@10 R/{letter}':>13} {f'ov@20 R/{letter}':>13} | "
        f"{f'rho R/{letter}':>15} | {f'cov@05 R/{letter}':>13} {f'cov@10 R/{letter}':>13} {f'cov@20 R/{letter}':>13} | "
        f"{f'top1 med R/{letter}':>15} {f'top1 p95 R/{letter}':>15}",
        flush=True,
    )
    print("-" * 151, flush=True)
    for label, row in [(str(layer), layers[str(layer)]) for layer in FULL] + [("avg", average)]:
        r, m = row["ridge"], row[ARCH]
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
    LIN, FULL = tuple(range(48)), tuple(range(3, 64, 4))
    assert age_feats(5).shape == (5, 3)
    lab = np.arange(4 * GQA * 7, dtype=np.float32).reshape(24, 7)
    assert kv_label(lab).shape == (4, 7)
    old_loss = globals()["LOSS"]
    old_label_dir = globals()["LABEL_DIR"]
    legacy = np.arange(16 * 24 * 7, dtype=np.float32).reshape(16, 24, 7)
    external = np.arange(16 * 4 * 7, dtype=np.float32).reshape(16, 4, 7)
    globals()["LABEL_DIR"] = None
    assert np.array_equal(layer_label({"label": legacy}, 3), kv_label(legacy[3]))
    globals()["LABEL_DIR"] = "/external"
    assert np.array_equal(layer_label({"label": external}, 3), external[3])
    globals()["LABEL_DIR"] = old_label_dir
    for mode in ("listwise", "mse", "bce"):
        globals()["LOSS"] = mode
        target = loss_target(np.abs(kv_label(lab)))
        assert target.shape == (7, 4) and torch.isfinite(target).all()
        if mode == "listwise":
            assert torch.allclose(target.sum(0), torch.ones(4))
        elif mode == "mse":
            assert torch.allclose(target.mean(0), torch.zeros(4), atol=1e-4)
        else:
            assert torch.all((target >= 0) & (target <= 1))
    assert torch.count_nonzero(loss_target(np.zeros((4, 7), dtype=np.float32))) == 0
    globals()["LOSS"] = old_loss
    truth = np.arange(28, dtype=np.float32).reshape(4, 7)
    metric = doc_metrics(truth.T, truth)
    assert metric["rho"] == 1.0 and all(metric[f"overlap@{k:.2f}"] == 1.0 for k in KFRAC)
    assert np.median(metric["_top1"]) == 0.0
    x = np.arange(35, dtype=np.float64).reshape(7, 5)
    mu, sd = input_stats([x], [0])
    xn = (torch.tensor(x, dtype=torch.float32) - torch.from_numpy(mu)) / torch.from_numpy(sd)
    model = PerHeadMLP(5)
    assert len({head[0].weight.data_ptr() for head in model.heads}) == 4
    assert xn.dtype == torch.float32 and model(xn).shape == (7, 4)
    sampled = sample_positions([5, 2], 3)
    sampled_again = sample_positions([5, 2], 3)
    assert np.array_equal(sampled[0], sampled_again[0]) and sampled[1] is None
    gate = FastKVzipGate(5)
    gate_score = gate(xn)
    assert gate_score.shape == (7, 4)
    assert torch.all((gate_score > 0) & (gate_score < 1))
    expected = 5 * (4 * GQA * GATE_DIM + 4 * GATE_DIM)
    expected += 4 * GQA * GATE_DIM + 2 * GATE_DIM + 4 * GQA + 4 * GATE_SINK * GATE_DIM
    assert sum(p.numel() for p in gate.parameters()) == expected
    print("self-check passed", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=os.path.join(DIR, "mlp_scorers_umax.npz"))
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if ARCH not in {"mlp", "gate"}:
        raise ValueError("ARCH must be mlp or gate")
    if LOSS not in {"listwise", "mse", "bce"}:
        raise ValueError("LOSS must be listwise, mse, or bce")
    if TRAIN_DEVICE not in {"cpu", "cuda"}:
        raise ValueError("TRAIN_DEVICE must be cpu or cuda")
    if TRAIN_DEVICE == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("TRAIN_DEVICE=cuda but CUDA is unavailable")
    if TRAIN_TOKENS_PER_DOC < 0:
        raise ValueError("TRAIN_TOKENS_PER_DOC must be non-negative")
    if HIDDEN < 1 or GATE_DIM < 1 or GATE_SINK < 1 or TAU <= 0 or LR <= 0 or EPOCHS < 1:
        raise ValueError("invalid scorer hyper-parameter")
    if WINDOW < 1:
        raise ValueError("WINDOW must be a positive number of preceding GDN layers")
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
    dims = [len(prev_layers(fi)) * 48 * len(COLS) + 3 for fi in range(len(FULL))]
    parameter_count = sum(
        sum(p.numel() for p in make_model(d_in).parameters())
        for d_in in dims
    )
    print(f"{ARCH}/{LOSS} parameters across {len(FULL)} layers: {parameter_count:,}", flush=True)

    layer_wall_seconds, layer_peak_gpu_memory_bytes = {}, {}
    for fi, layer in enumerate(FULL):
        layer_t0 = time.time()
        if TRAIN_DEVICE == "cuda":
            torch.cuda.reset_peak_memory_stats()
        Xs = [build_X(d, fi, COLS, True) for d in docs]
        Ls = [layer_label(d, fi) for d in docs]
        train_Xs = [x if pos is None else x[pos] for x, pos in zip(Xs, positions_np)]
        train_Ls = [label if pos is None else label[:, pos] for label, pos in zip(Ls, positions_np)]
        Ys = [np.sqrt(np.clip(label.T, 0, None)) for label in train_Ls]
        if TRAIN_DEVICE == "cuda":
            offsets = np.cumsum([0] + [d["n"] for d in docs])
            target_offsets = np.cumsum([0] + [x.shape[0] for x in train_Xs])
            slices = [slice(int(offsets[i]), int(offsets[i + 1])) for i in range(len(docs))]
            target_slices = [slice(int(target_offsets[i]), int(target_offsets[i + 1]))
                             for i in range(len(docs))]
            x_cuda = torch.from_numpy(np.concatenate(Xs)).to(TRAIN_DEVICE, dtype=torch.float32)
            targets_cuda = torch.cat([loss_target(label) for label in train_Ls]).to(TRAIN_DEVICE)
            positions = [None if pos is None else torch.from_numpy(pos).to(TRAIN_DEVICE)
                         for pos in positions_np]
        ridge_rows, mlp_rows = [], []
        fold_report = {}
        for subset in subsets:
            train = [i for i, d in enumerate(docs) if d["subset"] != subset]
            test = [i for i, d in enumerate(docs) if d["subset"] == subset]
            print(f"L{layer} fold {subset}: ridge", flush=True)
            ridge = fit_ridge(train_Xs, Ys, train)
            print(f"L{layer} fold {subset}: {ARCH}", flush=True)
            if TRAIN_DEVICE == "cuda":
                mlp = fit_mlp_cuda(
                    x_cuda, targets_cuda, slices, target_slices, positions,
                    train, dims[fi], f"L{layer} {subset}",
                )
            else:
                mlp = fit_mlp(train_Xs, train_Ls, train, f"L{layer} {subset}")
            save_mlp(store, mlp, f"fold-{subset}", fi)
            fold_ridge, fold_mlp = [], []
            for i in test:
                # Training-only subsampling invariant: held-out evaluation always uses every Xs/Ls row.
                rm = doc_metrics(predict_ridge(ridge, Xs[i]), Ls[i])
                mm = doc_metrics(
                    predict_mlp_cuda(mlp, x_cuda[slices[i]])
                    if TRAIN_DEVICE == "cuda" else predict_mlp(mlp, Xs[i]),
                    Ls[i],
                )
                ridge_rows.append(rm)
                mlp_rows.append(mm)
                fold_ridge.append(rm)
                fold_mlp.append(mm)
            fold_report[subset] = {"ridge": aggregate(fold_ridge), ARCH: aggregate(fold_mlp)}
            del ridge, mlp

        print(f"L{layer} full fit", flush=True)
        if TRAIN_DEVICE == "cuda":
            full_fit = fit_mlp_cuda(
                x_cuda, targets_cuda, slices, target_slices, positions,
                list(range(len(docs))), dims[fi], f"L{layer} full",
            )
        else:
            full_fit = fit_mlp(train_Xs, train_Ls, list(range(len(docs))), f"L{layer} full")
        save_mlp(store, full_fit, "full", fi)
        layers[str(layer)] = {
            "ridge": aggregate(ridge_rows),
            ARCH: aggregate(mlp_rows),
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
            f"overlap@0.10 ridge/{ARCH} "
            f"{100*layers[str(layer)]['ridge']['overlap@0.10']:.1f}/"
            f"{100*layers[str(layer)][ARCH]['overlap@0.10']:.1f}%",
            flush=True,
        )
        del Xs, Ls, train_Xs, train_Ls, Ys, full_fit
        if TRAIN_DEVICE == "cuda":
            del x_cuda, targets_cuda, positions
            torch.cuda.empty_cache()

    average = {
        "ridge": average_layers(layers, "ridge"),
        ARCH: average_layers(layers, ARCH),
    }
    print_table(layers, average)
    elapsed = time.time() - t0
    peak_gpu_memory_bytes = max(layer_peak_gpu_memory_bytes.values(), default=0)
    metric_definitions = {
        "aggregation": "For each layer, mean over all held-out documents (each predicted by its LOSO fold); rho/cov/overlap first average the 4 KV heads within a document. The average row is the arithmetic mean of the 16 layer summaries.",
        "rho": "Spearman(prediction, raw label) per document and KV head.",
        "cov@k": "raw label mass in predicted top max(4,int(k*n)) divided by the best possible mass.",
        "overlap@k": "intersection size of predicted and true top max(4,int(k*n)) divided by that count.",
        "top1_rank": "prediction rank of np.argmax(raw label), divided by n-1; reported over document/KV-head groups as median and 95th percentile. Label ties use the first argmax.",
    }
    meta = {
        "kind": KIND,
        "arch": ARCH,
        "model": ("four independent standardize -> Linear(d_in,H) -> GELU -> Linear(H,1) models per full layer"
                  if ARCH == "mlp" else "one Fast KVzip gate emitting all four KV heads per full layer"),
        "hidden": HIDDEN, "loss": LOSS, "rank_tau": TAU, "target_eps": EPS,
        "gate_dim": GATE_DIM, "gate_sink": GATE_SINK,
        "parameter_count": parameter_count,
        "mse_target": "sqrt(raw label), z-scored independently within each document/layer/KV-head group using torch.std correction=1",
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
        "window": WINDOW, "gqa": GQA, "recent_unused": RECENT,
        "cols": COLS, "signals": [SIGNALS[i] for i in COLS],
        "feature_dir": os.path.relpath(DIR, _REPO),
        "label_dir": os.path.relpath(LABEL_DIR, _REPO),
        "label_key": LABEL_KEY if LABEL_DIR else "label_qh",
        "feature_layout": f"preceding GDN layers in ascending order (last {WINDOW}, or all of them before the first full layers that have fewer), then 48 GDN heads, then [beta,g,vnorm], flattened per token; append [pos/n,(n-pos)/n,log1p(n-pos)/log1p(n)]. Input mu/sd use all training tokens and torch.std correction=1.",
        "weight_layout": ("W1=(hidden,d_in), b1=(hidden,), W2=(1,hidden), b2=(1,); mu/sd=(d_in,)"
                          if ARCH == "mlp" else
                          "q_proj, k_proj, q_norm, k_norm, b, k_base; one gate per layer; mu/sd=(d_in,)"),
        "ridge_baseline": {"lambda": RIDGE_LAMBDA, "target": "sqrt(raw label)", "precision": "float64 fit, float32 saved parameters not stored"},
        "linear_layers": list(LIN), "full_layers": list(FULL), "subsets": subsets,
        "metric_definitions": metric_definitions,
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
    example = (f"{KIND}__full__L0__kv0__W1" if ARCH == "mlp"
               else f"{KIND}__full__L0__q_proj_weight")
    print(f"\nsaved {len(store)} keys -> {out}", flush=True)
    print(f"example {example} shape={store[example].shape}; report -> {report_file}", flush=True)
    print(f"wall-clock {elapsed:.1f}s ({elapsed/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
