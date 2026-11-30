import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import SESSIONS
from .loo import KIND
from .model_identity import checkpoint_identity

LINEAR_LAYERS = [i for i in range(48) if i % 4 != 3]
FULL_LAYERS = list(range(3, 48, 4))
NUM_KV_HEADS = 2
NUM_QUERY_HEADS = 24
NUM_GDN_HEADS = 48
QSA_BLOCK_SIZE = 4
SNAPKV_WINDOW = 32
SNAPKV_POOL_SIZE = 7
_REPO_CONFIG = Path(__file__).resolve().parents[3] / "configs/qwen38_flash_next"
_REPO_SCORER = _REPO_CONFIG / "block_scorer.npz"
_REPO_KVZAP = _REPO_CONFIG / "kvzap_mlp.npz"
SCORER_PATH = os.environ.get("KVC_SCORER_PATH", str(_REPO_SCORER))
KVZAP_PATH = os.environ.get("KVC_KVZAP_PATH", str(_REPO_KVZAP))
_SCORERS = {}
_STACKED = {}
_KVZAP = {}
_SCORE_METHODS = ("paper_transfer", "snapkv", "triattention", "keydiff", "kvzap")


def context_hash(token_ids, n):
    values = np.asarray(token_ids[:n], dtype=np.int64)
    return hashlib.sha256(values.tobytes()).hexdigest()


def _parse_session(cfg):
    session = cfg.get("session")
    if session is None:
        return None
    assert isinstance(session, dict), f"invalid qwen38next session: {session!r}"
    key = session.get("key")
    op = session.get("op")
    assert isinstance(key, str) and key, f"invalid session key: {key!r}"
    assert op in ("create", "reuse"), f"invalid session op: {op!r}"
    return {"key": key, "op": op}


def _parse_probe(cfg, session, n=None):
    probe = cfg.get("probe")
    if probe is None:
        return []
    if isinstance(probe, list):
        assert len(probe) == len(set(probe)), (
            f"duplicate probe methods: {probe!r}"
        )
        assert set(probe) <= set(_SCORE_METHODS), (
            f"invalid probe methods: {probe!r}"
        )
        assert session is not None and session["op"] == "create", (
            "qwen38next prefill probes require session.op == 'create'"
        )
        return list(probe)
    assert isinstance(probe, dict) and set(probe) == {"kvzip"}, (
        f"invalid qwen38next probe: {probe!r}"
    )
    assert session is not None and session["op"] == "reuse", (
        "qwen38next kvzip probe requires session.op == 'reuse'"
    )
    item = probe["kvzip"]
    assert isinstance(item, dict) and set(item) == {"start", "end", "sink"}, (
        f"invalid qwen38next kvzip probe: {item!r}"
    )
    start, end, sink = (int(item[name]) for name in ("start", "end", "sink"))
    assert n is not None and 0 <= start < end <= n, (
        f"invalid qwen38next kvzip range [{start}, {end}) for n={n}"
    )
    assert sink == min(4, start), (
        f"invalid qwen38next kvzip sink {sink}; expected min(4, {start})"
    )
    return {"kvzip": {"start": start, "end": end, "sink": sink}}


def _proportional_budget(target, weights, upper, lower):
    """Integer budgets proportional to ``weights``, each within [lower, upper]
    and summing to ``target`` (exact piecewise-linear water-filling)."""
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


def gate_layer_weights(path, model=None):
    with np.load(path) as source:
        if model is not None:
            if "model" not in source:
                raise ValueError(f"gate table {path} was not calibrated on {model}; regenerate it from this checkpoint's records")
            stored = str(source["model"])
            try:
                expected = checkpoint_identity(model)
                stored_norm = checkpoint_identity(stored)
            except ValueError:
                expected = str(model)
                stored_norm = stored
            if stored_norm != expected:
                raise ValueError(f"gate table {path} was not calibrated on {model}; regenerate it from this checkpoint's records")
        heads = np.asarray(source["gate_heads"], dtype=np.float64)
        assert np.array_equal(source["full_layers"], FULL_LAYERS)
        assert int(source["gqa"]) == NUM_QUERY_HEADS // NUM_KV_HEADS
    assert heads.shape == (len(FULL_LAYERS), NUM_QUERY_HEADS), heads.shape
    assert np.isfinite(heads).all() and np.all((0 <= heads) & (heads <= 1)) and heads.sum() > 0, "invalid output gates"
    return heads.mean(1)


def budget_layers(n, prot, p, budget, gate_path=None):
    assert n % QSA_BLOCK_SIZE == prot % QSA_BLOCK_SIZE == 0
    total = n // QSA_BLOCK_SIZE
    protected = prot // QSA_BLOCK_SIZE
    body = total - protected
    flat_body = int(round(p * body))
    if budget == "flat":
        body_layers = np.full(len(FULL_LAYERS), flat_body, dtype=np.int64)
    else:
        assert budget == "gate", budget
        assert isinstance(gate_path, str) and gate_path, (
            "gate budget requires gate_path"
        )
        body_layers = _proportional_budget(
            flat_body * len(FULL_LAYERS),
            gate_layer_weights(gate_path),
            body,
            min(1, flat_body),
        )
    kept_blocks = protected + body_layers
    assert kept_blocks.sum() == (
        protected * len(FULL_LAYERS) + flat_body * len(FULL_LAYERS)
    )
    assert np.all((1 <= kept_blocks) & (kept_blocks <= total))
    kept = (kept_blocks * QSA_BLOCK_SIZE).astype(np.int64)
    return kept.tolist(), (n - kept).tolist()


def kvzip_global_budget(scores, n, prot, p):
    """Rank native 4-token QSA blocks globally by block mean, preserving total budget."""
    return adakv_qsa_budget(scores, n, prot, p, alpha=0.0)


def adakv_qsa_budget(scores, n, prot, p, alpha=0.2):
    """Ada-KV / global top-B allocation over native 4-token QSA block means."""
    assert n % QSA_BLOCK_SIZE == prot % QSA_BLOCK_SIZE == 0
    assert 0.0 <= alpha <= 1.0 and np.isfinite(alpha)
    array = np.asarray(scores, dtype=np.float64)
    assert array.shape == (len(FULL_LAYERS), n), array.shape
    assert np.isfinite(array).all()
    total = n // QSA_BLOCK_SIZE
    protected = prot // QSA_BLOCK_SIZE
    body = total - protected
    flat_body = int(round(p * body))
    target = len(FULL_LAYERS) * flat_body
    block_scores = array[:, prot:].reshape(len(FULL_LAYERS), body, QSA_BLOCK_SIZE).mean(2)
    if target == 0:
        body_layers = np.zeros(len(FULL_LAYERS), dtype=np.int64)
    elif target == block_scores.size:
        body_layers = np.full(len(FULL_LAYERS), body, dtype=np.int64)
    else:
        selected = np.argpartition(-block_scores.reshape(-1), target - 1)[:target]
        counts = np.bincount(
            selected // body, minlength=len(FULL_LAYERS)
        ).astype(np.float64)
        quota = (1.0 - alpha) * counts + alpha * float(flat_body)
        body_layers = _proportional_budget(
            target,
            np.maximum(quota, 1e-12),
            body,
            min(1, flat_body),
        )
    kept = ((protected + body_layers) * QSA_BLOCK_SIZE).astype(np.int64)
    assert kept.sum() == QSA_BLOCK_SIZE * (
        protected * len(FULL_LAYERS) + target
    )
    assert np.all((1 <= kept) & (kept <= n))
    return kept.tolist(), (n - kept).tolist()


def is_score_budget_qsa(budget):
    if budget == "kvzip_global":
        return True
    if isinstance(budget, str) and budget.startswith("adakv"):
        rest = budget[5:]
        val = float(rest) if rest else 0.2
        assert 0.0 <= val <= 1.0 and np.isfinite(val)
        return True
    return False


def score_budget_layers_qsa(budget, scores, n, prot, p):
    if budget == "kvzip_global":
        return kvzip_global_budget(scores, n, prot, p)
    assert isinstance(budget, str) and budget.startswith("adakv")
    rest = budget[5:]
    alpha = float(rest) if rest else 0.2
    return adakv_qsa_budget(scores, n, prot, p, alpha=alpha)


def _parse_stats_key(sampling_params):
    """Optional caller-supplied stats key (request-id independent stats lookup)."""
    extra = getattr(sampling_params, "extra_args", None)
    cfg = extra.get("kvc") if isinstance(extra, dict) else None
    key = cfg.get("stats_key") if isinstance(cfg, dict) else None
    if key is None:
        return None
    assert isinstance(key, str) and key, f"invalid kvc stats_key: {key!r}"
    return key


def parse_kvc(sampling_params, prompt_tokens=None, sessions=None):
    state = _parse_kvc_inner(sampling_params, prompt_tokens, sessions)
    if state is not None:
        state.setdefault("stats_key", _parse_stats_key(sampling_params))
    return state


def _parse_kvc_inner(sampling_params, prompt_tokens=None, sessions=None):
    extra = getattr(sampling_params, "extra_args", None)
    cfg = extra.get("kvc") if isinstance(extra, dict) else None
    if cfg is None:
        return None
    assert isinstance(cfg, dict), f"invalid kvc config: {cfg!r}"
    session = _parse_session(cfg)
    if session is not None and session["op"] == "reuse":
        stored = (SESSIONS if sessions is None else sessions).get(session["key"])
        if stored is None:
            raise KeyError(f"unknown qwen38next session {session['key']!r}")
        n = int(stored["n"])
        if prompt_tokens is not None:
            assert n <= prompt_tokens, (n, prompt_tokens)
        k_layers = list(stored["K_layers"])
        e_layers = list(stored["E_layers"])
        probe = _parse_probe(cfg, session, n)
        if probe:
            assert all(value == 0 for value in e_layers), (
                "qwen38next kvzip probe requires a full p=1 parent"
            )
        return {
            "n": n,
            "p": stored["p"],
            "prot": stored["prot"],
            "protect_requested": stored["protect_requested"],
            "budget": stored["budget"],
            "gate_path": stored.get("gate_path"),
            "gate_dump": None,
            "tri_dump": None,
            "K_layers": k_layers,
            "E_layers": e_layers,
            "K": max(k_layers),
            "E": min(e_layers),
            "K_blocks_layers": [k // QSA_BLOCK_SIZE for k in k_layers],
            "E_blocks_layers": [e // QSA_BLOCK_SIZE for e in e_layers],
            "method": stored["method"],
            "dump": None,
            "record": None,
            "record_finalized": False,
            "compacted": True,
            "session": session,
            "probe": probe,
            "recurrent_restored": False,
        }

    n = int(cfg["compact_at"])
    p = float(cfg["p"])
    protect_requested = int(cfg.get("protect", 0))
    method = cfg.get("method", "paper_transfer")
    budget = cfg.get("budget", "flat")
    gate_path = cfg.get("gate_path")
    gate_dump = cfg.get("gate_dump")
    tri_dump = cfg.get("tri_dump")
    record = cfg.get("record")
    probe = _parse_probe(cfg, session, n)
    assert method in (
        "identity", "recency", "paper_transfer", "snapkv", "triattention",
        "keydiff"
    ), method
    assert budget in ("flat", "gate"), budget
    assert n > 0 and n % QSA_BLOCK_SIZE == 0, (
        f"compact_at must align to QSA block size {QSA_BLOCK_SIZE}: {n}"
    )
    assert 0 <= protect_requested <= n and 0 < p <= 1
    if prompt_tokens is not None:
        assert n <= prompt_tokens, (n, prompt_tokens)
    prot = (
        (protect_requested + QSA_BLOCK_SIZE - 1) // QSA_BLOCK_SIZE
    ) * QSA_BLOCK_SIZE
    k_layers, e_layers = budget_layers(n, prot, p, budget, gate_path)
    if method == "identity":
        assert all(k == n for k in k_layers), "identity requires p=1"
    if probe:
        assert method == "identity" and all(k == n for k in k_layers), (
            "qwen38next probe parent must be identity p=1"
        )
    dump = cfg.get("dump")
    assert dump is None or isinstance(dump, str)
    assert gate_dump is None or isinstance(gate_dump, str)
    assert tri_dump is None or isinstance(tri_dump, str)
    if tri_dump is not None:
        assert method == "triattention" and p == 1.0 and budget == "flat", (
            "TriAttention calibration requires triattention p=1 flat"
        )
    if record is not None:
        assert isinstance(record, dict), f"invalid kvc record config: {record!r}"
        record = {
            "start": int(record["start"]),
            "end": int(record["end"]),
            "features": bool(record.get("features", False)),
            "gate_tokens": bool(record.get("gate_tokens", False)),
        }
        assert not record["gate_tokens"] or record["features"]
        assert method == "identity" and p == 1.0 and budget == "flat", (
            "QSA recording requires identity p=1 flat"
        )
        assert n <= record["start"] < record["end"]
        if prompt_tokens is not None:
            assert record["end"] <= prompt_tokens
    return {
        "n": n,
        "p": p,
        "prot": prot,
        "protect_requested": protect_requested,
        "budget": budget,
        "gate_path": gate_path,
        "gate_dump": gate_dump,
        "tri_dump": tri_dump,
        "K_layers": k_layers,
        "E_layers": e_layers,
        "K": max(k_layers),
        "E": min(e_layers),
        "K_blocks_layers": [k // QSA_BLOCK_SIZE for k in k_layers],
        "E_blocks_layers": [e // QSA_BLOCK_SIZE for e in e_layers],
        "method": method,
        "dump": dump,
        "record": record,
        "record_finalized": False,
        "compacted": False,
        "session": session,
        "probe": probe,
        "recurrent_restored": False,
    }


def build_x(feats, n, fi, window, gather_features=None):
    previous = [
        j for j, layer in enumerate(LINEAR_LAYERS)
        if layer < FULL_LAYERS[fi]
    ][-window:]
    values = feats[previous, :n]
    if gather_features is not None:
        values = gather_features(values)
    raw = values.float()
    clamped = torch.stack(
        (
            raw[..., 0].clamp(0.0, 1.0),
            raw[..., 1].clamp(max=0.0),
            raw[..., 2].clamp(min=0.0),
        ),
        dim=-1,
    )
    return clamped.permute(1, 0, 2, 3).reshape(n, -1)


def _load_scorer(path, device):
    device = torch.device(device)
    cached = _SCORERS.get(path)
    if cached is None:
        with np.load(path) as source:
            meta = json.loads(str(source["meta_json"]))
            assert meta["arch"] == "mlp"
            assert meta["signals"] == ["beta", "g", "vnorm"]
            assert meta["linear_layers"][: len(LINEAR_LAYERS)] == LINEAR_LAYERS
            assert meta["full_layers"][: len(FULL_LAYERS)] == FULL_LAYERS
            assert not meta.get("uses_age_feats", False), (
                f"{path} uses deprecated age_feats; retrain with pure GDN signals"
            )
            kind = meta["kind"]
            if kind != KIND:
                raise ValueError(f"{path} uses {kind}; retrain the Flash-Next scorer with actual sparse-attention LOO labels")
            window = int(meta["window"])
            params = []
            for fi in range(len(FULL_LAYERS)):
                expected_dim = len([layer for layer in LINEAR_LAYERS if layer < FULL_LAYERS[fi]][-window:]) * NUM_GDN_HEADS * 3
                row = []
                for kv in range(NUM_KV_HEADS):
                    prefix = f"{kind}__full__L{fi}__kv{kv}__"
                    entry = {
                        key: torch.as_tensor(source[prefix + key], dtype=torch.float32, device=device)
                        for key in ("mu", "sd", "W1", "b1", "W2", "b2")
                    }
                    assert entry["W1"].shape[1] == expected_dim, (
                        f"{path} L{fi} kv{kv} input dim {entry['W1'].shape[1]} != pure-GDN {expected_dim}"
                    )
                    row.append(entry)
                params.append(row)
        cached = _SCORERS[path] = (kind, window, device, params)
    elif cached[2] != device:
        del _SCORERS[path]
        return _load_scorer(path, device)
    return cached[0], cached[1], cached[3]


def _stacked_params(path, device):
    # Stack the 12 x NUM_KV_HEADS MLPs so one batched MLP per KV head covers every layer. The
    # first full layer's shorter input is left-padded (mu 0, sd 1, zero W1 columns): adds zeros.
    kind, window, params = _load_scorer(path, device)
    key = (id(params), str(device))
    if key not in _STACKED:
        width = max(values["W1"].shape[1] for row in params for values in row)

        def stack(name, fill=0.0):
            rows = []
            for row in params:
                tensors = [values[name] for values in row]
                if name in ("mu", "sd", "W1"):
                    tensors = [F.pad(t, (width - t.shape[-1], 0), value=fill) for t in tensors]
                rows.append(torch.stack(tensors))
            return torch.stack(rows)

        previous = [
            [j for j, layer in enumerate(LINEAR_LAYERS) if layer < FULL_LAYERS[fi]][-window:]
            for fi in range(len(FULL_LAYERS))
        ]
        _STACKED[key] = (
            previous, stack("mu"), stack("sd", 1.0), stack("W1"),
            stack("b1"), stack("W2")[:, :, 0], stack("b2")[:, :, 0],
        )
    return _STACKED[key]


@torch.no_grad()
def paper_transfer_scores(feats, n, path=SCORER_PATH, gather_features=None):
    """Predict each KV head's normalized LOO from pure GDN signals; share the max for QSA selection.

    The 12 layers run as one batched MLP per KV head over token chunks; GDN windows are still
    gathered per layer. Same arithmetic as paper_transfer_scores_serial, kept as the reference.
    """
    previous, mu, sd, w1, b1, w2, b2 = _stacked_params(path, feats.device)
    layers, width = len(FULL_LAYERS), w1.shape[-1]
    chunk = int(os.environ.get("KVC_SCORER_CHUNK", "8192"))
    out = torch.empty((layers, n), dtype=torch.float32, device=feats.device)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        rows = []
        for rows_fi in previous:
            values = feats[rows_fi, start:end]
            if gather_features is not None:
                values = gather_features(values)
            raw = values.float()
            clamped = torch.stack(
                (
                    raw[..., 0].clamp(0.0, 1.0),
                    raw[..., 1].clamp(max=0.0),
                    raw[..., 2].clamp(min=0.0),
                ),
                dim=-1,
            )
            signals = clamped.permute(1, 0, 2, 3).reshape(end - start, -1)
            rows.append(F.pad(signals, (width - signals.shape[1], 0)))
        x = torch.stack(rows)
        best = None
        for k in range(NUM_KV_HEADS):
            z = (x - mu[:, k, None]) / sd[:, k, None]
            hidden = F.gelu(torch.baddbmm(b1[:, k, None], z, w1[:, k].transpose(1, 2)))
            score = torch.sigmoid(torch.baddbmm(b2[:, k, None, None], hidden, w2[:, k, :, None])[..., 0])
            best = score if best is None else torch.maximum(best, score)
        out[:, start:end] = best
    return out.cpu().numpy().astype(np.float32, copy=False)


@torch.no_grad()
def paper_transfer_scores_serial(feats, n, path=SCORER_PATH, gather_features=None):
    """Predict each KV head's normalized LOO; share the max for QSA selection."""
    kind, window, params = _load_scorer(path, feats.device)
    output = []
    for fi in range(len(FULL_LAYERS)):
        x = build_x(feats, n, fi, window, gather_features)
        head_scores = []
        for values in params[fi]:
            assert x.shape[1] == values["W1"].shape[1]
            hidden = F.gelu(F.linear(
                (x - values["mu"]) / values["sd"],
                values["W1"], values["b1"],
            ))
            head_scores.append(torch.sigmoid(F.linear(
                hidden, values["W2"], values["b2"]
            ))[:, 0])
        # QSA shares one token list across KV heads. This combines predictions
        # for selection only; training labels retain the original per-head norm.
        output.append(torch.stack(head_scores, dim=1).amax(dim=1))
    return torch.stack(output).cpu().numpy().astype(np.float32, copy=False)


def _load_kvzap(path, device):
    device = torch.device(device)
    resolved = path or os.environ.get("KVC_KVZAP_PATH") or KVZAP_PATH
    cached = _KVZAP.get(resolved)
    if cached is None:
        with np.load(resolved) as source:
            meta = json.loads(str(source["meta_json"]))
            assert list(meta["full_layers"]) == FULL_LAYERS, (
                f"{resolved} full_layers {meta.get('full_layers')} != {FULL_LAYERS}"
            )
            expected_d = int(meta.get("d_model", 2560))
            assert expected_d > 0, f"invalid Flash-Next KVzap d_model {expected_d}"
            layers = []
            for fi in range(len(FULL_LAYERS)):
                w1 = torch.as_tensor(source[f"L{fi}__W1"], dtype=torch.float32, device=device)
                b1 = torch.as_tensor(source[f"L{fi}__b1"], dtype=torch.float32, device=device)
                w2 = torch.as_tensor(source[f"L{fi}__W2"], dtype=torch.float32, device=device)
                b2 = torch.as_tensor(source[f"L{fi}__b2"], dtype=torch.float32, device=device)
                assert w1.ndim == 2 and w1.shape[1] == expected_d, (
                    f"unexpected Flash-Next KVzap W1 shape {tuple(w1.shape)} vs d_model={expected_d}"
                )
                assert b1.shape == (w1.shape[0],), f"unexpected Flash-Next KVzap b1 shape {tuple(b1.shape)}"
                assert w2.shape == (NUM_KV_HEADS, w1.shape[0]) and b2.shape == (NUM_KV_HEADS,), (
                    f"unexpected Flash-Next KVzap W2/b2 shapes {tuple(w2.shape)} / {tuple(b2.shape)}"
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
def kvzap_chunk_scores(hidden, fi, path=None, return_heads=False):
    """Score post-input_layernorm hidden states ``[T, d_model]`` for QSA layer ``fi``."""
    assert 0 <= fi < len(FULL_LAYERS)
    w1, b1, w2, b2 = _load_kvzap(path, hidden.device)[fi]
    assert hidden.ndim == 2 and hidden.shape[1] == w1.shape[1], (
        f"unexpected hidden shape {tuple(hidden.shape)} vs {w1.shape[1]}"
    )
    chunk = int(os.environ.get("KVC_SCORER_CHUNK", "8192"))
    total = hidden.shape[0]
    out = torch.empty((NUM_KV_HEADS, total), dtype=torch.float32, device=hidden.device)
    for start in range(0, total, chunk):
        end = min(start + chunk, total)
        act = F.gelu(F.linear(hidden[start:end].float(), w1, b1))
        out[:, start:end] = F.linear(act, w2, b2).transpose(0, 1)
    return out if return_heads else out.amax(0)


@torch.no_grad()
def snapkv_layer_scores(
    queries, keys, query_start, pool_size=SNAPKV_POOL_SIZE, return_heads=False
):
    """Return one shared QSA-token score vector from SnapKV observations."""
    window, query_heads, head_dim = queries.shape
    n, kv_heads, key_dim = keys.shape
    assert head_dim == key_dim and query_heads % kv_heads == 0
    assert 0 <= query_start and query_start + window <= n
    assert pool_size > 0 and pool_size % 2 == 1
    groups = query_heads // kv_heads
    q = queries.reshape(window, kv_heads, groups, head_dim).permute(1, 2, 0, 3)
    k = keys.permute(1, 0, 2)
    logits = torch.einsum("hgwd,hnd->hgwn", q.float(), k.float())
    logits.mul_(head_dim**-0.5)
    key_positions = torch.arange(n, device=logits.device)
    query_positions = torch.arange(
        query_start, query_start + window, device=logits.device
    )
    logits.masked_fill_(
        key_positions.view(1, 1, 1, n)
        > query_positions.view(1, 1, window, 1),
        -torch.inf,
    )
    importance = torch.softmax(logits, dim=-1).sum(2).div_(window)
    pooled = F.max_pool1d(
        importance.reshape(kv_heads * groups, 1, n),
        kernel_size=pool_size,
        stride=1,
        padding=pool_size // 2,
    ).reshape(kv_heads, groups, n)
    # Native QSA has one block list shared by both KV heads: retain the union.
    heads = pooled.mean(1)
    return heads if return_heads else heads.amax(0)


@torch.no_grad()
def kvzip_layer_scores(
    queries,
    sink_keys,
    target_keys,
    own_prev_keys,
    new_keys,
    tile=128,
    return_heads=False,
):
    """Restricted-denominator KVzip s1 scores for one reconstruction chunk."""
    count, query_heads, head_dim = queries.shape
    target = target_keys.shape[0]
    own_prev = own_prev_keys.shape[0]
    kv_heads = new_keys.shape[1]
    assert query_heads % kv_heads == 0
    assert new_keys.shape == (count, kv_heads, head_dim)
    assert all(
        keys.shape[1:] == (kv_heads, head_dim)
        for keys in (sink_keys, target_keys, own_prev_keys)
    )
    keys = torch.cat((sink_keys, target_keys, own_prev_keys, new_keys), 0)
    keys = keys.permute(1, 0, 2)
    groups = query_heads // kv_heads
    grouped = queries.reshape(
        count, kv_heads, groups, head_dim
    ).permute(1, 2, 0, 3)
    result = torch.zeros(
        (kv_heads, target), dtype=torch.float32, device=queries.device
    )
    own_base = sink_keys.shape[0] + target
    for lo in range(0, count, tile):
        hi = min(count, lo + tile)
        width = hi - lo
        key_end = own_base + own_prev + hi
        logits = torch.matmul(
            grouped[:, :, lo:hi], keys[:, :key_end].transpose(-2, -1)[:, None]
        ).float()
        logits.mul_(head_dim**-0.5)
        causal = torch.ones(
            width, width, dtype=torch.bool, device=queries.device
        ).triu(1)
        logits[..., own_base + own_prev + lo :].masked_fill_(
            causal[None, None], -torch.inf
        )
        probs = torch.softmax(logits, dim=-1)[
            ..., sink_keys.shape[0] : own_base
        ]
        result = torch.maximum(result, probs.amax(dim=(1, 2)))
    # Flash-Next QSA exposes one physical block list shared by both KV heads.
    return result if return_heads else result.amax(0)


def select_keep(scores, n, prot, k_layers, method):
    """Select native 4-token QSA blocks by block-mean score in original order."""
    assert n % QSA_BLOCK_SIZE == prot % QSA_BLOCK_SIZE == 0
    assert method in (*_SCORE_METHODS, "kvzip", "recency", "identity"), method
    assert len(k_layers) == len(FULL_LAYERS)
    prot_blocks = prot // QSA_BLOCK_SIZE
    prefix_blocks = np.arange(prot_blocks, dtype=np.int64)
    offsets = np.arange(QSA_BLOCK_SIZE, dtype=np.int64)
    token_output = []
    block_output = []
    if method not in ("identity", "recency") and any(k < n for k in k_layers):
        assert scores.shape == (len(FULL_LAYERS), n) and np.isfinite(scores).all()
    for fi in range(len(FULL_LAYERS)):
        k = k_layers[fi]
        assert 0 <= prot <= k <= n and k % QSA_BLOCK_SIZE == 0
        if k == n:
            token_output.append(np.arange(n, dtype=np.int64))
            block_output.append(np.arange(n // QSA_BLOCK_SIZE, dtype=np.int64))
            continue
        assert method != "identity", "identity requires all tokens"
        keep_body_blocks = (k - prot) // QSA_BLOCK_SIZE
        if method == "recency":
            chosen = np.arange(n // QSA_BLOCK_SIZE - keep_body_blocks, n // QSA_BLOCK_SIZE, dtype=np.int64)
        else:
            block_scores = scores[fi, prot:].reshape(-1, QSA_BLOCK_SIZE).mean(1)
            chosen = np.sort(np.argsort(-block_scores, kind="stable")[:keep_body_blocks] + prot_blocks)
        kept_blocks = np.concatenate((prefix_blocks, chosen))
        block_output.append(kept_blocks)
        token_output.append((kept_blocks[:, None] * QSA_BLOCK_SIZE + offsets).reshape(-1))
    return token_output, block_output
