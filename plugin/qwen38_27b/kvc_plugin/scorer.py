import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import SESSIONS

_REPO_CONFIG = Path(__file__).resolve().parents[3] / "configs/qwen38_27b"
_REPO_SCORER = _REPO_CONFIG / "mlp_scorers_umax.npz"
_REPO_KVZAP = _REPO_CONFIG / "kvzap_mlp.npz"
_REPO_GATE = _REPO_CONFIG / "gate_heads.json"
SCORER_PATH = os.environ.get("KVC_SCORER_PATH", str(_REPO_SCORER))
KVZAP_PATH = os.environ.get("KVC_KVZAP_PATH", str(_REPO_KVZAP))
GATE_PATH = os.environ.get("KVC_GATE_PATH", str(_REPO_GATE))
KIND = "free3"
LINEAR_LAYERS = [i for i in range(64) if i % 4 != 3]
FULL_LAYERS = list(range(3, 64, 4))
_SCORERS = {}
_STACKED = {}
_KVZAP = {}
_GATE_KV = None


def context_hash(prompt_token_ids, n):
    tokens = np.asarray(prompt_token_ids[:n], dtype=np.int64)
    return hashlib.sha256(tokens.tobytes()).hexdigest()


def build_X(feats, n, lin, full, fi, cols, window):
    prev = [j for j, layer in enumerate(lin) if layer < full[fi]][-window:]
    raw = feats[prev][..., cols].astype(np.float32)
    if cols == [0, 1, 2]:
        raw = np.stack(
            (
                np.clip(raw[..., 0], 0.0, 1.0),
                np.minimum(raw[..., 1], 0.0),
                np.maximum(raw[..., 2], 0.0),
            ),
            axis=-1,
        )
    return raw.transpose(1, 0, 2, 3).reshape(n, -1)


def build_X_gpu(feats, n, lin, full, fi, cols, window):
    prev = [j for j, layer in enumerate(lin) if layer < full[fi]][-window:]
    raw = feats[prev][..., cols].float()
    if cols == [0, 1, 2]:
        raw = torch.stack(
            (
                raw[..., 0].clamp(0.0, 1.0),
                raw[..., 1].clamp(max=0.0),
                raw[..., 2].clamp(min=0.0),
            ),
            dim=-1,
        )
    return raw.permute(1, 0, 2, 3).reshape(n, -1)


def _load_scorer(path, device):
    device = torch.device(device)
    cached = _SCORERS.get(path)
    if cached is None:
        with np.load(path) as npz:
            meta = json.loads(str(npz["meta_json"]))
            assert meta["arch"] == "mlp"
            assert LINEAR_LAYERS == meta["linear_layers"]
            assert FULL_LAYERS == meta["full_layers"]
            assert meta["signals"] == ["beta", "g", "vnorm"]
            assert not meta.get("uses_age_feats", False), (
                f"{path} uses deprecated age_feats; retrain with pure GDN signals"
            )
            kind = meta.get("kind", KIND)
            assert kind in ("free3", "pure_gdn_umax"), (
                f"{path} uses incompatible kind {kind!r}; expected 'free3'"
            )
            window = int(meta["window"])
            params = []
            for fi in range(16):
                expected_dim = len([layer for layer in LINEAR_LAYERS if layer < FULL_LAYERS[fi]][-window:]) * 48 * 3
                row = []
                for kv in range(4):
                    prefix = f"{kind}__full__L{fi}__kv{kv}__"
                    entry = {
                        key: torch.as_tensor(
                            npz[prefix + key],
                            dtype=torch.float32,
                            device=device,
                        )
                        for key in ("mu", "sd", "W1", "b1", "W2", "b2")
                    }
                    assert entry["W1"].shape[1] == expected_dim, (
                        f"{path} L{fi} kv{kv} input dim {entry['W1'].shape[1]} != pure-GDN {expected_dim}"
                    )
                    row.append(entry)
                params.append(row)
        cached = _SCORERS[path] = (window, device, params)
    elif cached[1] != device:
        cached = _SCORERS[path] = (
            cached[0],
            device,
            [
                [{key: value.to(device) for key, value in p.items()} for p in row]
                for row in cached[2]
            ],
        )
    return cached[0], cached[2]


def _stacked_params(path, device, head_start, num_kv_heads):
    # Stack the 16 x num_kv_heads MLPs into batched tensors so one batched MLP scores every
    # (layer, KV head) at once. The first full layer has only three GDN layers before it: its
    # input is left-padded to the common width (mu 0, sd 1, zero W1 columns), which adds zeros.
    window, params = _load_scorer(path, device)
    key = (id(params), str(device), head_start, num_kv_heads)
    if key not in _STACKED:
        heads = range(head_start, head_start + num_kv_heads)
        width = max(params[fi][kv]["W1"].shape[1] for fi in range(16) for kv in heads)

        def stack(name, fill=0.0):
            rows = []
            for fi in range(16):
                row = [params[fi][kv][name] for kv in heads]
                if name in ("mu", "sd", "W1"):
                    row = [F.pad(t, (width - t.shape[-1], 0), value=fill) for t in row]
                rows.append(torch.stack(row))
            return torch.stack(rows)

        prev = [
            [j for j, layer in enumerate(LINEAR_LAYERS) if layer < FULL_LAYERS[fi]][-window:]
            for fi in range(16)
        ]
        index = torch.tensor([[0] * (window - len(p)) + p for p in prev], device=device)
        valid = torch.tensor(
            [[False] * (window - len(p)) + [True] * len(p) for p in prev], device=device
        )
        _STACKED[key] = (
            index, valid, stack("mu"), stack("sd", 1.0), stack("W1"),
            stack("b1"), stack("W2")[:, :, 0], stack("b2")[:, :, 0],
        )
    return _STACKED[key]


def scorer_scores(feats, n, device, path=SCORER_PATH, head_start=0, num_kv_heads=4):
    # The 16 x num_kv_heads MLPs run batched over layers and token chunks, with the scores
    # copied to the host once. Same arithmetic as scorer_scores_serial, kept as the reference.
    assert num_kv_heads in (1, 2, 4) and 0 <= head_start <= 4 - num_kv_heads
    if os.environ.get("KVC_SCORER_CPU") == "1":
        return scorer_scores_serial(feats, n, device, path, head_start, num_kv_heads)
    if not torch.is_tensor(feats):
        feats = torch.as_tensor(feats, device=device)
    index, valid, mu, sd, w1, b1, w2, b2 = _stacked_params(path, device, head_start, num_kv_heads)
    chunk = int(os.environ.get("KVC_SCORER_CHUNK", "8192"))
    out = torch.empty((16, n, num_kv_heads), dtype=torch.float32, device=feats.device)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        raw = feats[:, start:end][index][..., [0, 1, 2]].float()
        clamped = torch.stack(
            (
                raw[..., 0].clamp(0.0, 1.0),
                raw[..., 1].clamp(max=0.0),
                raw[..., 2].clamp(min=0.0),
            ),
            dim=-1,
        )
        part = clamped * valid[:, :, None, None, None]
        X = part.permute(0, 2, 1, 3, 4).reshape(16, end - start, -1)
        # One batched matmul per KV head over all 16 layers: a head's arithmetic does not
        # depend on how many heads this rank holds, so TP slices match the full run bitwise.
        for k in range(num_kv_heads):
            Z = (X - mu[:, k, None]) / sd[:, k, None]
            hidden = F.gelu(torch.baddbmm(b1[:, k, None], Z, w1[:, k].transpose(1, 2)))
            logits = torch.baddbmm(b2[:, k, None, None], hidden, w2[:, k, :, None])[..., 0]
            out[:, start:end, k] = torch.sigmoid(logits)
    return out.cpu().numpy()


def scorer_scores_serial(feats, n, device, path=SCORER_PATH, head_start=0, num_kv_heads=4):
    # Features contain all 48 GDN heads; each rank evaluates only its KV MLPs.
    assert num_kv_heads in (1, 2, 4) and 0 <= head_start <= 4 - num_kv_heads
    window, params = _load_scorer(path, device)
    cpu = os.environ.get("KVC_SCORER_CPU") == "1"
    if cpu:
        if torch.is_tensor(feats):
            feats = feats.cpu().numpy()
        feats = feats.astype(np.float32)
    elif not torch.is_tensor(feats):
        feats = torch.as_tensor(feats, device=device)

    out = []
    for fi in range(16):
        if cpu:
            X = build_X(
                feats, n, LINEAR_LAYERS, FULL_LAYERS, fi, [0, 1, 2], window
            )
            X = torch.as_tensor(X, dtype=torch.float32, device=device)
        else:
            X = build_X_gpu(
                feats, n, LINEAR_LAYERS, FULL_LAYERS, fi, [0, 1, 2], window
            )
        scores = []
        for kv in range(head_start, head_start + num_kv_heads):
            P = params[fi][kv]
            assert X.shape[1] == P["W1"].shape[1], (
                f"feature/weight mismatch L{fi} kv{kv}: "
                f"{X.shape[1]} vs {P['W1'].shape[1]}"
            )
            hidden = F.gelu(
                F.linear((X - P["mu"]) / P["sd"], P["W1"], P["b1"])
            )
            scores.append(
                torch.sigmoid(F.linear(hidden, P["W2"], P["b2"]))[:, 0]
            )
        out.append(torch.stack(scores, 1).cpu().numpy())
    return np.stack(out).astype(np.float32, copy=False)


def _load_kvzap(path, device):
    device = torch.device(device)
    resolved = path or os.environ.get("KVC_KVZAP_PATH") or KVZAP_PATH
    cached = _KVZAP.get(resolved)
    if cached is None:
        with np.load(resolved) as npz:
            meta = json.loads(str(npz["meta_json"]))
            assert FULL_LAYERS == list(meta["full_layers"]), (
                f"{resolved} full_layers {meta.get('full_layers')} != {FULL_LAYERS}"
            )
            layers = []
            for fi in range(16):
                if f"L{fi}__W1" in npz:
                    w1 = torch.as_tensor(npz[f"L{fi}__W1"], dtype=torch.float32, device=device)
                    b1 = torch.as_tensor(npz[f"L{fi}__b1"], dtype=torch.float32, device=device)
                    w2 = torch.as_tensor(npz[f"L{fi}__W2"], dtype=torch.float32, device=device)
                    b2 = torch.as_tensor(npz[f"L{fi}__b2"], dtype=torch.float32, device=device)
                else:
                    kind = meta.get("kind", "hs_kvzap")
                    w1 = torch.as_tensor(npz[f"{kind}__full__L{fi}__kv0__W1"], dtype=torch.float32, device=device)
                    b1 = torch.as_tensor(npz[f"{kind}__full__L{fi}__kv0__b1"], dtype=torch.float32, device=device)
                    w2 = torch.stack([
                        torch.as_tensor(npz[f"{kind}__full__L{fi}__kv{kv}__W2"], dtype=torch.float32, device=device).reshape(-1)
                        for kv in range(4)
                    ])
                    b2 = torch.stack([
                        torch.as_tensor(npz[f"{kind}__full__L{fi}__kv{kv}__b2"], dtype=torch.float32, device=device).reshape(())
                        for kv in range(4)
                    ])
                assert w1.ndim == 2 and w1.shape[1] == 5120, f"unexpected KVzap W1 shape {tuple(w1.shape)}"
                assert b1.shape == (w1.shape[0],), f"unexpected KVzap b1 shape {tuple(b1.shape)}"
                assert w2.shape == (4, w1.shape[0]) and b2.shape == (4,), (
                    f"unexpected KVzap W2/b2 shapes {tuple(w2.shape)} / {tuple(b2.shape)}"
                )
                layers.append((w1, b1, w2, b2))
        cached = _KVZAP[resolved] = (device, layers)
    elif cached[0] != device:
        cached = _KVZAP[resolved] = (
            device,
            [tuple(t.to(device) for t in row) for row in cached[1]],
        )
    return cached[1]


@torch.no_grad()
def kvzap_chunk_scores(hidden, fi, path=None, head_start=0, num_kv_heads=4):
    """Score post-input_layernorm hidden states ``[T, 5120]`` for full-attention layer ``fi``."""
    assert 0 <= fi < 16
    assert num_kv_heads in (1, 2, 4) and 0 <= head_start <= 4 - num_kv_heads
    assert hidden.ndim == 2 and hidden.shape[1] == 5120, f"unexpected hidden shape {tuple(hidden.shape)}"
    w1, b1, w2, b2 = _load_kvzap(path, hidden.device)[fi]
    w2_local = w2[head_start : head_start + num_kv_heads]
    b2_local = b2[head_start : head_start + num_kv_heads]
    chunk = int(os.environ.get("KVC_SCORER_CHUNK", "8192"))
    total = hidden.shape[0]
    out = torch.empty((total, num_kv_heads), dtype=torch.float32, device=hidden.device)
    for start in range(0, total, chunk):
        end = min(start + chunk, total)
        act = F.gelu(F.linear(hidden[start:end].float(), w1, b1))
        out[start:end] = F.linear(act, w2_local, b2_local)
    return out


def kv_gate_scores(path, stat="mean"):
    with open(path) as source:
        g = np.asarray(json.load(source)["scores"][stat], dtype=np.float64)
    assert g.shape == (16, 24), f"unexpected gate score shape {g.shape}"
    return g.reshape(16, 4, 6).mean(-1)


def _proportional_budget(target, weights, upper, lower):
    """Integer budgets proportional to ``weights``, each within [lower, upper]
    and summing to ``target``.

    The real-valued solution is k_i = clip(lam * w_i, lower, upper) for the lam
    at which the clipped values sum to ``target`` (water-filling with box
    constraints); it is found exactly on the piecewise-linear breakpoints.
    Entries at a bound stay there; the others are rounded to integers by
    largest remainder, ties broken by index so the result is deterministic.
    """
    w = np.asarray(weights, dtype=np.float64)
    h = len(w)
    assert h > 0 and np.all(w > 0) and np.all(np.isfinite(w)), (
        f"budget weights must be positive and finite: {w}"
    )
    assert lower * h <= target <= upper * h, (
        f"budget {target} not reachable with {h} entries in [{lower}, {upper}]"
    )
    if target == lower * h:
        return np.full(h, lower, dtype=np.int64)
    if target == upper * h:
        return np.full(h, upper, dtype=np.int64)

    def clipped_total(lam):
        return float(np.minimum(upper, np.maximum(lower, lam * w)).sum())

    points = np.unique(np.concatenate([lower / w, upper / w]))
    totals = np.array([clipped_total(point) for point in points])
    j = int(np.searchsorted(totals, target))
    assert 0 < j < len(points), (target, totals)
    low, high = points[j - 1], points[j]
    mid = (low + high) / 2
    active = (lower < mid * w) & (mid * w < upper)
    assert active.any(), (target, low, high)
    fixed = clipped_total(low) - float((low * w[active]).sum())
    lam = (target - fixed) / float(w[active].sum())

    real = lam * w
    k = np.empty(h, dtype=np.int64)
    at_lower = real <= lower
    at_upper = real >= upper
    k[at_lower] = lower
    k[at_upper] = upper
    free = ~(at_lower | at_upper)
    base = np.floor(real[free]).astype(np.int64)
    short = target - int(k[~free].sum()) - int(base.sum())
    assert 0 <= short <= len(base), (short, len(base))
    fraction = real[free] - base
    base[np.argsort(-fraction, kind="stable")[:short]] += 1
    k[free] = base
    assert k.sum() == target, f"allocation drifted: {k.sum()} != {target}"
    assert np.all((lower <= k) & (k <= upper)), (k, lower, upper)
    return k


def layer_power_budget(gate_kv, n, p, gamma, k_min=4):
    """Per-layer budgets proportional to the gate weight ** gamma.

    Returns a (16, 4) array whose rows are constant: the four KV heads of a
    layer share the layer's budget, and the allocation itself is made over the
    16 layers so that no rounding can split the heads of one layer.
    """
    g = np.asarray(gate_kv, dtype=np.float64)
    w = np.clip(g.mean(1), 1e-12, None) ** float(gamma)
    k_avg = int(round(p * n))
    per_layer = _proportional_budget(k_avg * 16, w, n, min(k_min, k_avg))
    return np.repeat(per_layer[:, None], 4, axis=1)


def _gate_kv():
    global _GATE_KV
    if _GATE_KV is None:
        _GATE_KV = kv_gate_scores(os.environ.get("KVC_GATE_PATH", GATE_PATH))
    return _GATE_KV


def budget_layers(n, prot, p, budget):
    assert n > 0 and 0 <= prot <= n and 0 <= p <= 1, (
        f"invalid kvc parameters: compact_at={n}, p={p}, protect={prot}"
    )
    budget_error = (
        f"invalid kvc budget: {budget!r}; expected flat, lpow<gamma>, "
        "pyramid, or pyramid<beta>"
    )
    assert isinstance(budget, str), budget_error
    gamma = beta = None
    if budget == "flat":
        pass
    elif budget.startswith("lpow") and len(budget) > 4:
        try:
            gamma = float(budget[4:])
        except ValueError as error:
            raise AssertionError(budget_error) from error
        assert gamma >= 0 and np.isfinite(gamma), budget_error
    elif budget.startswith("pyramid"):
        try:
            beta = float(budget[7:]) if len(budget) > 7 else 20.0
        except ValueError as error:
            raise AssertionError(budget_error) from error
        assert beta > 0 and np.isfinite(beta), budget_error
    else:
        raise AssertionError(budget_error)
    if budget == "flat":
        K_layers = [prot + int(round(p * (n - prot)))] * 16
    elif gamma is not None:
        kb = layer_power_budget(_gate_kv(), n - prot, p, gamma)
        K_layers = [prot + int(value) for value in kb[:, 0]]
    else:
        body = n - prot
        k_avg = int(round(p * body))
        k_min = k_avg / beta
        k_max = 2 * k_avg - k_min
        weights = np.array(
            [k_max - fi * (k_max - k_min) / 15 for fi in range(16)],
            dtype=np.float64,
        )
        if k_avg == 0:
            weights.fill(1.0)
        kb = _proportional_budget(k_avg * 16, weights, body, min(4, k_avg))
        K_layers = [prot + int(value) for value in kb]
    E_layers = [n - value for value in K_layers]
    assert all(1 <= value <= n for value in K_layers), (
        f"kvc requires 1 <= K_layers <= compact_at={n}: {K_layers}"
    )
    return K_layers, E_layers


def _round_layer_budget(quota, target, cap):
    # The four-token safeguard cannot exceed the requested average budget.
    # This matches the flat/lpow/pyramid short-context convention without
    # increasing the total retention budget.
    assert 0 <= target <= len(quota) * cap, (target, cap)
    k_min = min(4, cap, target // len(quota))
    k = np.clip(np.floor(quota).astype(np.int64), k_min, cap)
    frac = quota - np.floor(quota)
    diff = target - int(k.sum())
    order = list(np.argsort(-frac, kind="stable"))
    guard = 0
    while diff != 0:
        moved = False
        for fi in (order if diff > 0 else list(reversed(order))):
            if diff > 0 and k[fi] < cap:
                k[fi] += 1; diff -= 1; moved = True
            elif diff < 0 and k[fi] > k_min:
                k[fi] -= 1; diff += 1; moved = True
            if diff == 0:
                break
        assert moved, "kvzip_global budget cannot reach target"
        guard += 1
        assert guard <= cap + 1
    return k


def kvzip_global_budget(scores, n, prot, p):
    """KVzip-faithful allocation: global sort of all (layer, token, head) scores;
    per-layer budgets emerge from each layer's share of the global top-B pairs.
    Heads within a layer stay equal (block-table layout invariant); largest-remainder
    rounding keeps sum(4*(K_L - prot)) == 64*round(p*(n - prot)) exactly."""
    assert scores.shape == (16, n, 4), "kvzip_global requires all four KV heads"
    assert n > 0 and 0 <= prot <= n and 0 <= p <= 1
    body = scores[:, prot:n, :].astype(np.float64, copy=False).reshape(16, -1)
    cap = n - prot
    k_avg = int(round(p * cap))
    target = 16 * k_avg
    k_min = min(4, k_avg)
    assert prot + k_avg >= 1, "kvc requires at least one retained token per layer"
    assert 16 * k_min <= target <= 16 * cap, (target, cap)
    B = 4 * target
    flat = body.reshape(-1)
    if B == 0:
        counts = np.zeros(16, dtype=np.int64)
    elif B >= flat.size:
        counts = np.full(16, cap * 4, dtype=np.int64)
    else:
        idx = np.argpartition(-flat, B - 1)[:B]
        counts = np.bincount(idx // body.shape[1], minlength=16).astype(np.int64)
    quota = counts / 4.0
    k = _round_layer_budget(quota, target, cap)
    K_layers = [int(prot + v) for v in k]
    E_layers = [n - value for value in K_layers]
    return K_layers, E_layers


def adakv_layer_budget(scores, n, prot, p, alpha=0.2):
    """Ada-KV allocation across layers with equal heads (block-table invariant).

    Feng et al. (NeurIPS 2025, arXiv:2407.11550) print the Algorithm 2 safeguard
    as alpha * adaptive + (1 - alpha) * uniform, but the official FFY0/AdaKV
    AdaptiveSnapKVCluster uses budget = round(counts * (1 - floor_ratio) +
    floor_capacity), with floor_capacity = floor_ratio * base_capacity.
    Appendix A.3 ("a smaller alpha allows for more aggressive budget allocation")
    agrees with the code: (1 - alpha) adaptively and alpha uniformly. We follow
    the code with the paper's fixed alpha = 0.2, applied across layers while
    keeping each layer's four heads equal. Alpha = 0 reduces to
    kvzip_global_budget; alpha = 1 reduces to the flat allocation.
    """
    assert scores.shape == (16, n, 4), "adakv requires all four KV heads"
    assert n > 0 and 0 <= prot <= n and 0 <= p <= 1
    assert 0 <= alpha <= 1 and np.isfinite(alpha), f"invalid kvc adakv alpha: {alpha!r}"
    body = scores[:, prot:n, :].astype(np.float64, copy=False).reshape(16, -1)
    cap = n - prot
    k_avg = int(round(p * cap))
    target = 16 * k_avg
    k_min = min(4, k_avg)
    assert prot + k_avg >= 1, "kvc requires at least one retained token per layer"
    assert 16 * k_min <= target <= 16 * cap, (target, cap)
    B = 4 * target
    flat = body.reshape(-1)
    if B == 0:
        counts = np.zeros(16, dtype=np.int64)
    elif B >= flat.size:
        counts = np.full(16, cap * 4, dtype=np.int64)
    else:
        idx = np.argpartition(-flat, B - 1)[:B]
        counts = np.bincount(idx // body.shape[1], minlength=16).astype(np.int64)
    quota = (1 - alpha) * counts / 4.0 + alpha * k_avg
    k = _round_layer_budget(quota, target, cap)
    K_layers = [int(prot + v) for v in k]
    E_layers = [n - value for value in K_layers]
    return K_layers, E_layers


def _adakv_alpha(budget):
    budget_error = (
        f"invalid kvc budget: {budget!r}; expected adakv or "
        "adakv<alpha> with finite 0 <= alpha <= 1"
    )
    assert isinstance(budget, str) and budget.startswith("adakv"), budget_error
    try:
        alpha = float(budget[5:]) if len(budget) > 5 else 0.2
    except ValueError as error:
        raise AssertionError(budget_error) from error
    assert 0 <= alpha <= 1 and np.isfinite(alpha), budget_error
    return alpha


def is_score_budget(budget):
    if budget == "kvzip_global":
        return True
    if isinstance(budget, str) and budget.startswith("adakv"):
        _adakv_alpha(budget)
        return True
    return False


def score_budget_layers(budget, scores, n, prot, p):
    if budget == "kvzip_global":
        return kvzip_global_budget(scores, n, prot, p)
    return adakv_layer_budget(scores, n, prot, p, _adakv_alpha(budget))


def validate_fork(fork):
    budget = fork.get("budget")
    is_pyramid = isinstance(budget, str) and budget.startswith("pyramid")
    is_adakv = isinstance(budget, str) and budget.startswith("adakv")
    assert budget in ("lpow1.0", "flat") or is_pyramid or is_score_budget(budget), (
        f"invalid kvc fork budget: {budget!r}"
    )
    assert ("method" in fork) ^ ("scores" in fork), (
        "fork requires exactly one of method or scores"
    )
    if "method" in fork:
        method = fork["method"]
        assert method in ("umax", "snapkv_qa", "kvzip", "kvzap", "triattention", "keydiff")
        if method == "umax":
            assert budget in ("lpow1.0", "flat") or is_pyramid or is_adakv
        if method == "kvzap":
            assert budget in ("kvzip_global", "flat") or is_adakv
        if method == "keydiff":
            assert budget == "flat"
    assert 0 <= float(fork["p"]) <= 1, f"invalid kvc fork p: {fork['p']}"


def _validate_forks(cfg, session):
    forks = cfg.get("forks", [])
    assert isinstance(forks, list), f"invalid kvc forks: {forks!r}"
    if "forks" in cfg:
        assert session is not None and session["op"] == "create", (
            "kvc forks require session.op == 'create'"
        )
    return forks


def _parse_session(cfg):
    session = cfg.get("session")
    if session is None:
        return None
    assert isinstance(session, dict), f"invalid kvc session: {session!r}"
    key = session.get("key")
    op = session.get("op")
    assert isinstance(key, str) and key, f"invalid kvc session key: {key!r}"
    assert op in ("create", "reuse"), f"invalid kvc session op: {op!r}"
    return {"key": key, "op": op}


def _parse_probe(cfg, session, n=None):
    probe = cfg.get("probe")
    if probe is None:
        return None
    if isinstance(probe, list):
        assert session is not None and session["op"] == "create", (
            "kvc prefill probes require session.op == 'create'"
        )
        assert len(set(probe)) == len(probe) and set(probe) <= {"snapkv", "kvzap"}, (
            f"invalid kvc probe: {probe!r}"
        )
        return list(probe)
    assert isinstance(probe, dict) and set(probe) == {"kvzip"}, (
        f"invalid kvc probe: {probe!r}"
    )
    assert session is not None and session["op"] == "reuse", (
        "kvc kvzip probe requires session.op == 'reuse'"
    )
    item = probe["kvzip"]
    assert isinstance(item, dict) and set(item) == {"start", "end", "sink"}, (
        f"invalid kvc kvzip probe: {item!r}"
    )
    start, end, sink = (int(item[name]) for name in ("start", "end", "sink"))
    assert n is not None and 0 <= start < end <= n, (
        f"invalid kvc kvzip range [{start}, {end}) for n={n}"
    )
    assert sink == min(4, start), (
        f"invalid kvc kvzip sink {sink}; expected min(4, {start})"
    )
    return {"kvzip": {"start": start, "end": end, "sink": sink}}


def _parse_stats_key(cfg):
    """Optional caller-supplied stats key (see docs: request-id independence)."""
    key = cfg.get("stats_key")
    if key is None:
        return None
    assert isinstance(key, str) and key, f"invalid kvc stats_key: {key!r}"
    return key


def parse_kvc(sampling_params, prompt_tokens=None, sessions=None):
    extra = getattr(sampling_params, "extra_args", None)
    cfg = extra.get("kvc") if isinstance(extra, dict) else None
    if cfg is None:
        return None
    session = _parse_session(cfg)
    raw_forks = _validate_forks(cfg, session)
    if session is not None and session["op"] == "reuse":
        stored = (SESSIONS if sessions is None else sessions).get(session["key"])
        if stored is None:
            raise KeyError(f"unknown kvc session {session['key']!r}")
        n = int(stored["n"])
        if prompt_tokens is not None:
            assert n <= prompt_tokens, (
                f"kvc compact_at={n} exceeds prompt length {prompt_tokens}"
            )
        K_layers = list(stored["K_layers"])
        E_layers = list(stored["E_layers"])
        probe = _parse_probe(cfg, session, n)
        if probe is not None:
            assert all(value == 0 for value in E_layers), (
                "kvc kvzip probe requires a full p=1.0 session"
            )
        state = {
            "n": n,
            "p": stored["p"],
            "prot": stored["prot"],
            "budget": stored["budget"],
            # Caller-supplied key for the stats dict; lets evaluators read stats
            # back without depending on vLLM's (randomised) request id.
            "stats_key": _parse_stats_key(cfg),
            "K_layers": K_layers,
            "E_layers": E_layers,
            "K": max(K_layers),
            "E": min(E_layers),
            "dump": None,
            "keep_from": None,
            "compacted": True,
            "session": session,
            "gdn_restored": False,
            "forks": [],
        }
        if probe is not None:
            state["probe"] = probe
        return state

    n = int(cfg["compact_at"])
    p = float(cfg["p"])
    prot = int(cfg.get("protect", 0))
    budget = cfg.get("budget", "flat")
    assert n > 0 and 0 <= prot <= n and 0 <= p <= 1, (
        f"invalid kvc parameters: compact_at={n}, p={p}, protect={prot}"
    )
    assert isinstance(budget, str), f"invalid kvc budget: {budget!r}"
    if prompt_tokens is not None:
        assert n <= prompt_tokens, (
            f"kvc compact_at={n} exceeds prompt length {prompt_tokens}"
        )

    K_layers, E_layers = budget_layers(n, prot, p, budget)
    probe = _parse_probe(cfg, session, n)
    forks = []
    keys = {session["key"]} if session is not None else set()
    for fork in raw_forks:
        assert isinstance(fork, dict), f"invalid kvc fork: {fork!r}"
        key = fork.get("key")
        assert isinstance(key, str) and key, f"invalid kvc fork key: {key!r}"
        assert key not in keys, f"duplicate kvc fork key: {key!r}"
        keys.add(key)
        fork_p = float(fork["p"])
        fork_budget = fork["budget"]
        assert 0 <= fork_p <= 1, f"invalid kvc fork p: {fork_p}"
        if "dump" in fork:
            assert isinstance(fork["dump"], str), (
                f"invalid kvc fork dump: {fork['dump']!r}"
            )
        fork_K, fork_E = budget_layers(n, prot, fork_p, fork_budget)
        forks.append(
            {
                "key": key,
                "p": fork_p,
                "budget": fork_budget,
                "K_layers": fork_K,
                "E_layers": fork_E,
                "dump": fork.get("dump"),
            }
        )
    state = {
        "n": n,
        "p": p,
        "prot": prot,
        "budget": budget,
        "K_layers": K_layers,
        "E_layers": E_layers,
        "K": max(K_layers),
        "E": min(E_layers),
        # Caller-supplied key for the stats dict; lets evaluators read stats back
        # without depending on vLLM's (randomised) request id.
        "stats_key": _parse_stats_key(cfg),
        "dump": cfg.get("dump"),
        "keep_from": cfg.get("keep_from"),
        "compacted": False,
        "session": session,
        "forks": forks,
    }
    if probe is not None:
        state["probe"] = probe
    return state


def select_keep(scores, n, prot, K_layers):
    # Scores and selections contain only this rank's contiguous KV-head slice.
    assert scores.ndim == 3 and scores.shape[:2] == (16, n)
    assert scores.shape[2] in (1, 2, 4)
    keep = []
    prefix = np.arange(prot)
    for fi in range(16):
        budget = K_layers[fi] - prot
        row = []
        for kv in range(scores.shape[2]):
            rest = (
                np.argsort(-scores[fi, prot:, kv], kind="stable")[:budget] + prot
            )
            row.append(
                np.sort(np.concatenate([prefix, rest])).astype(
                    np.int64, copy=False
                )
            )
        keep.append(row)
    return keep
