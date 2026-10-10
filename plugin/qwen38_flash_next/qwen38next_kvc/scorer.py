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
_REPO_SCORER = (
    Path(__file__).resolve().parents[3]
    / "configs/qwen38_flash_next/block_scorer.npz"
)
SCORER_PATH = os.environ.get(
    "KVC_SCORER_PATH",
    str(_REPO_SCORER),
)
_SCORERS = {}
_STACKED = {}
_SCORE_METHODS = ("paper_transfer", "snapkv", "triattention", "keydiff")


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


def _largest_remainder(target, weights, upper, lower):
    weights = np.asarray(weights, dtype=np.float64)
    assert lower * len(weights) <= target <= upper * len(weights)
    raw = weights / weights.sum() * target
    values = np.clip(np.floor(raw), lower, upper).astype(np.int64)
    remainder = raw - values
    short = int(target - values.sum())
    while short > 0:
        choices = np.flatnonzero(values < upper)
        for index in choices[np.argsort(-remainder[choices])][:short]:
            values[index] += 1
            short -= 1
            remainder[index] = -np.inf
    while short < 0:
        choices = np.flatnonzero(values > lower)
        for index in choices[np.argsort(remainder[choices])][:-short]:
            values[index] -= 1
            short += 1
            remainder[index] = np.inf
    assert values.sum() == target
    return values


def gate_layer_weights(path, model=None):
    with np.load(path) as source:
        if model is not None and ("model" not in source or str(source["model"]) != checkpoint_identity(model)):
            raise ValueError(f"gate table {path} was not calibrated on {model}")
        heads = np.asarray(source["gate_heads"], dtype=np.float64)
        assert np.array_equal(source["full_layers"], FULL_LAYERS)
        assert int(source["gqa"]) == NUM_QUERY_HEADS // NUM_KV_HEADS
    assert heads.shape == (len(FULL_LAYERS), NUM_QUERY_HEADS), heads.shape
    assert np.isfinite(heads).all() and np.all((0 <= heads) & (heads <= 1)) and heads.sum() > 0, "invalid output gates"
    # Match the paper allocator: max inside each GQA group, then the layer mean.
    return heads.reshape(len(FULL_LAYERS), NUM_KV_HEADS, -1).max(2).mean(1)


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
        body_layers = _largest_remainder(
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
    """Rank individual tokens globally, then align each layer's count to four."""
    assert n % QSA_BLOCK_SIZE == prot % QSA_BLOCK_SIZE == 0
    array = np.asarray(scores, dtype=np.float64)
    assert array.shape == (len(FULL_LAYERS), n), array.shape
    assert np.isfinite(array).all()
    total = n // QSA_BLOCK_SIZE
    protected = prot // QSA_BLOCK_SIZE
    body = total - protected
    flat_body = int(round(p * body))
    target = len(FULL_LAYERS) * flat_body
    token_scores = array[:, prot:]
    token_target = target * QSA_BLOCK_SIZE
    if target == 0:
        body_layers = np.zeros(len(FULL_LAYERS), dtype=np.int64)
    elif token_target == token_scores.size:
        body_layers = np.full(len(FULL_LAYERS), body, dtype=np.int64)
    else:
        selected = np.argpartition(-token_scores.reshape(-1), token_target - 1)[:token_target]
        counts = np.bincount(
            selected // (n - prot), minlength=len(FULL_LAYERS)
        ).astype(np.float64)
        body_layers = _largest_remainder(
            target,
            np.maximum(counts, 1e-12),
            body,
            min(1, flat_body),
        )
    kept = ((protected + body_layers) * QSA_BLOCK_SIZE).astype(np.int64)
    assert kept.sum() == QSA_BLOCK_SIZE * (
        protected * len(FULL_LAYERS) + target
    )
    assert np.all((1 <= kept) & (kept <= n))
    return kept.tolist(), (n - kept).tolist()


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
        "identity", "paper_transfer", "snapkv", "triattention",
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


def age_feats(n, device):
    pos = torch.arange(n, dtype=torch.float32, device=device)
    length = torch.tensor(float(n), dtype=torch.float32, device=device)
    return torch.stack(
        (pos / length, (length - pos) / length,
         torch.log1p(length - pos) / torch.log1p(length)),
        dim=1,
    )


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
            kind = meta["kind"]
            if kind != KIND:
                raise ValueError(f"{path} uses {kind}; retrain the Flash-Next scorer with actual sparse-attention LOO labels")
            params = []
            for fi in range(len(FULL_LAYERS)):
                row = []
                for kv in range(NUM_KV_HEADS):
                    prefix = f"{kind}__full__L{fi}__kv{kv}__"
                    row.append({
                        key: torch.as_tensor(source[prefix + key], dtype=torch.float32, device=device)
                        for key in ("mu", "sd", "W1", "b1", "W2", "b2")
                    })
                params.append(row)
        cached = _SCORERS[path] = (kind, int(meta["window"]), device, params)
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
    """Predict each KV head's normalized LOO; share the max for QSA selection.

    The 12 layers run as one batched MLP per KV head over token chunks; GDN windows are still
    gathered per layer.
    """
    previous, mu, sd, w1, b1, w2, b2 = _stacked_params(path, feats.device)
    layers, width = len(FULL_LAYERS), w1.shape[-1]
    age = age_feats(n, feats.device)
    chunk = int(os.environ.get("KVC_SCORER_CHUNK", "8192"))
    out = torch.empty((layers, n), dtype=torch.float32, device=feats.device)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        rows = []
        for rows_fi in previous:
            values = feats[rows_fi, start:end]
            if gather_features is not None:
                values = gather_features(values)
            signals = values.permute(1, 0, 2, 3).reshape(end - start, -1).float()
            rows.append(F.pad(signals, (width - 3 - signals.shape[1], 0)))
        x = torch.cat((torch.stack(rows), age[start:end].expand(layers, -1, -1)), dim=2)
        best = None
        for k in range(NUM_KV_HEADS):
            z = (x - mu[:, k, None]) / sd[:, k, None]
            hidden = F.gelu(torch.baddbmm(b1[:, k, None], z, w1[:, k].transpose(1, 2)))
            score = torch.sigmoid(torch.baddbmm(b2[:, k, None, None], hidden, w2[:, k, :, None])[..., 0])
            best = score if best is None else torch.maximum(best, score)
        out[:, start:end] = best
    return out.cpu().numpy().astype(np.float32, copy=False)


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
    """Select tokens in original order; only unchanged layers reuse old groups."""
    assert n % QSA_BLOCK_SIZE == prot % QSA_BLOCK_SIZE == 0
    assert method in (*_SCORE_METHODS, "kvzip", "identity"), method
    assert len(k_layers) == len(FULL_LAYERS)
    prefix = np.arange(prot, dtype=np.int64)
    token_output = []
    block_output = []
    if method != "identity" and any(k < n for k in k_layers):
        assert scores.shape == (len(FULL_LAYERS), n) and np.isfinite(scores).all()
    for fi in range(len(FULL_LAYERS)):
        k = k_layers[fi]
        assert 0 <= prot <= k <= n and k % QSA_BLOCK_SIZE == 0
        if k == n:
            token_output.append(np.arange(n, dtype=np.int64))
            block_output.append(np.arange(n // QSA_BLOCK_SIZE, dtype=np.int64))
            continue
        assert method != "identity", "identity requires all tokens"
        body = np.argsort(-scores[fi, prot:], kind="stable")[:k - prot] + prot
        body = np.sort(body)
        token_output.append(np.concatenate((prefix, body)))
        block_output.append(None)  # Rebuild every pruned layer from raw indexer keys.
    return token_output, block_output
