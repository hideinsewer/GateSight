import os
import re
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from . import STATS, check_engine_config
from .keydiff_math import score_keys as keydiff_score_keys
from .scorer import (
    FULL_LAYERS,
    LINEAR_LAYERS,
    budget_layers,
    is_score_budget,
    kvzap_chunk_scores,
    score_budget_layers,
    validate_fork,
    parse_kvc,
    scorer_scores,
    select_keep,
)
from .tri_math import build_weights, pair_components, score_keys as triattention_score_keys

_CTX = None
_CURRENT_GDN_LAYER = None
_RUNNER = None
_ORIGINAL_COMMON_METADATA = None
_TRI_STATS = None
WORKER_SESSIONS: dict[str, dict] = {}


def _tp_info():
    from vllm.distributed import (
        get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size,
    )
    return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


def _gather_heads(tensor, dim):
    """Concatenate contiguous rank slices in TP-rank order; a TP=1 no-op.

    Kept small so CPU tests can substitute concatenation without distributed.
    """
    if _tp_info()[1] == 1:
        return tensor
    from vllm.distributed import get_tp_group
    return get_tp_group().all_gather(tensor.contiguous(), dim=dim)


def _new_session(state, block_ids):
    return {
        **{name: state[name] for name in ("n", "prot", "p", "budget")},
        "K_layers": list(state["K_layers"]), "E_layers": list(state["E_layers"]),
        "block_ids": block_ids, "gdn": {}, "probe_scores": {},
        "probe_seconds": {"snapkv": 0.0, "kvzip": 0.0, "kvzap": 0.0}, "kvzip_coverage": None,
    }


def _record_stats(req_id, state, stats):
    """Store stats under the caller's key when given, else under the request id."""
    key = state.get("stats_key") or req_id
    STATS[str(key)] = stats


def pop_stats(worker, request_id):
    return STATS.pop(request_id, None)


def probe_seconds(worker, session_key, method=None):
    seconds = WORKER_SESSIONS[session_key]["probe_seconds"]
    return dict(seconds) if method is None else float(seconds[method])


def release_session_worker(worker, key):
    # No block-pool access: dropping these references releases GDN/probe tensors.
    WORKER_SESSIONS.pop(key, None)
    states = _worker_states(worker.model_runner)
    for req_id, state in list(states.items()):
        if (state.get("session") or {}).get("key") == key:
            states.pop(req_id)


def _worker_states(runner):
    states = getattr(runner, "_kvc_states", None)
    if states is None:
        states = runner._kvc_states = {}
    return states


def _request_state(runner, req_id):
    states = _worker_states(runner)
    state = states.get(req_id)
    if state is None:
        request = runner.requests[req_id]
        state = parse_kvc(
            request.sampling_params, len(request.prompt_token_ids), WORKER_SESSIONS
        )
        if state is not None:
            check_engine_config(runner.vllm_config)
            if not hasattr(runner, "_kvc_seq_lens_buffer"):
                max_reqs = runner.seq_lens.shape[0]
                max_tokens = runner.scheduler_config.max_num_batched_tokens
                runner._kvc_seq_lens_buffer = torch.empty_like(runner.seq_lens)
                runner._kvc_seq_lens_layers_buffer = torch.empty(
                    (16, max_reqs),
                    dtype=runner.seq_lens.dtype,
                    device=runner.seq_lens.device,
                )
                runner._kvc_e_req_gpu = torch.zeros(
                    max_reqs, dtype=torch.int32, device=runner.device
                )
                runner._kvc_e_req_layers_gpu = torch.zeros(
                    (16, max_reqs), dtype=torch.int32, device=runner.device
                )
                runner._kvc_e_tok = torch.zeros(
                    max_tokens, dtype=torch.int64, device=runner.device
                )
                runner._kvc_e_tok_layers = torch.zeros(
                    (16, max_tokens), dtype=torch.int64, device=runner.device
                )
            session_cfg = state.get("session")
            if session_cfg is not None and session_cfg["op"] == "create":
                key = session_cfg["key"]
                assert key not in WORKER_SESSIONS, f"kvc worker session {key!r} already exists"
                WORKER_SESSIONS[key] = _new_session(state, {
                    gid: list(ids) for gid, ids in enumerate(request.block_ids)
                })
            states[req_id] = state
    return state


def _common_attention_metadata(*args, **kwargs):
    ctx = _CTX
    if ctx is None or not ctx["has_compacted"]:
        return _ORIGINAL_COMMON_METADATA(*args, **kwargs)

    runner = ctx["runner"]
    seq_lens = kwargs["seq_lens"]
    buf = runner._kvc_seq_lens_buffer[: seq_lens.shape[0]]
    buf.copy_(seq_lens)
    buf[: ctx["num_reqs"]].sub_(ctx["e_req_gpu"])
    kwargs["seq_lens"] = buf

    seq_lens_cpu = kwargs.get("_seq_lens_cpu")
    if seq_lens_cpu is not None:
        seq_lens_cpu = seq_lens_cpu.clone()
        seq_lens_cpu[: ctx["num_reqs"]].sub_(ctx["e_req_cpu"])
        kwargs["_seq_lens_cpu"] = seq_lens_cpu

    upper = kwargs.get("seq_lens_cpu_upper_bound")
    if upper is not None:
        upper = upper.clone()
        upper[: ctx["num_reqs"]].sub_(ctx["e_req_cpu"])
        kwargs["seq_lens_cpu_upper_bound"] = upper

    kwargs["max_seq_len"] = max(ctx["reduced_seq_lens"])
    return _ORIGINAL_COMMON_METADATA(*args, **kwargs)


@torch.no_grad()
def _stash_features(layer_index, value, g, beta):
    ctx = _CTX
    if ctx is None or not ctx["has_kvc_prefill"]:
        return
    if value.shape[0] != sum(count for _, _, _, count in ctx["prefill_segments"]):
        return
    linear_index = LINEAR_LAYERS.index(layer_index)
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        if state is None or start >= state["n"]:
            continue
        count = min(count, state["n"] - start)
        if count <= 0:
            continue
        end = offset + count
        if "feats" not in state:
            state["feats"] = torch.empty(
                (48, state["n"], 48, 3),
                dtype=torch.float16,
                device=value.device,
            )
            state["seen"] = np.zeros((48, state["n"]), dtype=np.bool_)
        dst = state["feats"][linear_index, start : start + count]
        # Qwen GDN heads are TP-sharded, including b/a after an optional
        # replicated projection (qwen_gdn_linear_attn.py:604-611, 1410-1426).
        # Gather only this layer/chunk's fp16 signals, not recurrent states.
        signals = torch.stack((
            beta[offset:end].to(torch.float16),
            g[offset:end].to(torch.float16),
            value[offset:end].float().norm(dim=-1).to(torch.float16),
        ), dim=-1)
        assert signals.shape[1] == 48 // _tp_info()[1]
        dst.copy_(_gather_heads(signals, dim=1))
        state["seen"][linear_index, start : start + count] = True


def _full_attention_layers(runner):
    contexts = runner.compilation_config.static_forward_context
    groups = runner.kv_cache_config.kv_cache_groups
    name_to_gid = {
        name: gid
        for gid, group in enumerate(groups)
        for name in group.layer_names
    }
    found = {}
    for name, layer in contexts.items():
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        if match is None:
            continue
        layer_index = int(match.group(1))
        if layer_index in FULL_LAYERS and hasattr(layer, "kv_cache"):
            found[layer_index] = (name, layer, name_to_gid[name])
    assert sorted(found) == FULL_LAYERS, (
        f"kvc expected full-attention layers {FULL_LAYERS}, got {sorted(found)}"
    )
    return [found[index] for index in FULL_LAYERS]


def _tri_stats():
    global _TRI_STATS
    if _TRI_STATS is not None:
        return _TRI_STATS
    path = os.environ.get("KVC_TRI_STATS")
    assert path, "KVC_TRI_STATS must point to TriAttention calibration stats"
    assert os.path.isfile(path), f"KVC_TRI_STATS file not found: {path}"
    assert _RUNNER is not None, "kvc worker is unavailable"
    names = ("q_mean_real", "q_mean_imag", "q_abs_mean")
    with np.load(path) as source:
        assert all(name in source for name in names), (
            f"KVC_TRI_STATS requires arrays {names}"
        )
        arrays = [source[name] for name in names]
        assert all(array.shape == (16, 24, 128) for array in arrays), (
            f"invalid KVC_TRI_STATS shapes {[array.shape for array in arrays]}"
        )
        _TRI_STATS = tuple(
            torch.as_tensor(array, device=_RUNNER.device, dtype=torch.float32)
            for array in arrays
        )
    return _TRI_STATS


@torch.no_grad()
def triattention_local_scores(keys, q_mean_real, q_mean_imag, q_abs_mean, head_start):
    heads = keys.shape[1]
    if heads == 4:
        return triattention_score_keys(keys, q_mean_real, q_mean_imag, q_abs_mean)
    # tri_math's public reference accepts four heads. Reuse its weights/pair
    # layout and the same arithmetic on this rank's contiguous GQA groups.
    w, extra = build_weights(q_mean_real, q_mean_imag, q_abs_mean, keys.shape[0] - 1)
    queries = slice(6 * head_start, 6 * (head_start + heads))
    key_values = keys.to(torch.bfloat16)
    trig = torch.matmul(
        key_values.permute(1, 0, 2),
        w[queries].reshape(heads, 6, 256).permute(0, 2, 1).to(torch.bfloat16),
    ).float()
    key_re, key_im = pair_components(key_values.float())
    key_abs = torch.sqrt(key_re.square() + key_im.square())
    mlr = torch.matmul(
        key_abs.permute(1, 0, 2),
        extra[queries].reshape(heads, 6, 128).permute(0, 2, 1),
    )
    return (trig + mlr).permute(1, 0, 2).max(dim=-1).values


@torch.no_grad()
def triattention_scores(runner, parent):
    q_mean_real, q_mean_imag, q_abs_mean = _tri_stats()
    n = parent["n"]
    layers = _full_attention_layers(runner)
    torch.cuda.synchronize()
    started = time.perf_counter()
    scores = []
    positions = np.arange(n, dtype=np.int64)
    for fi, (_, layer, gid) in enumerate(layers):
        kv = layer.kv_cache
        assert kv.dim() == 4 and tuple(kv.shape[1::2]) == (4 // _tp_info()[1], 512), (
            f"kvc unexpected KV shape {tuple(kv.shape)}"
        )
        block_size = kv.shape[2]
        row = np.asarray(
            parent["block_ids"][gid], dtype=np.int64
        )
        assert len(row) == -(-n // block_size)
        blocks = torch.as_tensor(
            row[positions // block_size], device=kv.device, dtype=torch.long
        )
        offsets = torch.as_tensor(
            positions % block_size, device=kv.device, dtype=torch.long
        )
        keys = kv[blocks, :, offsets, :256]
        scores.append(
            triattention_local_scores(
                keys,
                q_mean_real[fi],
                q_mean_imag[fi],
                q_abs_mean[fi],
                _tp_info()[0] * kv.shape[1],
            )
        )
    score_tensor = torch.stack(scores).float()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    probe_seconds = parent.setdefault("probe_seconds", {})
    probe_seconds["triattention"] = probe_seconds.get("triattention", 0.0) + seconds
    result = score_tensor.cpu().numpy()
    assert result.shape == (16, n, 4 // _tp_info()[1]) and result.dtype == np.float32
    parent["probe_scores"]["triattention"] = result
    return result


@torch.no_grad()
def keydiff_scores(runner, parent):
    n = parent["n"]
    layers = _full_attention_layers(runner)
    torch.cuda.synchronize()
    started = time.perf_counter()
    scores = []
    positions = np.arange(n, dtype=np.int64)
    for _, layer, gid in layers:
        kv = layer.kv_cache
        assert kv.dim() == 4 and tuple(kv.shape[1::2]) == (4 // _tp_info()[1], 512), (
            f"kvc unexpected KV shape {tuple(kv.shape)}"
        )
        block_size = kv.shape[2]
        row = np.asarray(
            parent["block_ids"][gid], dtype=np.int64
        )
        assert len(row) == -(-n // block_size)
        blocks = torch.as_tensor(
            row[positions // block_size], device=kv.device, dtype=torch.long
        )
        offsets = torch.as_tensor(
            positions % block_size, device=kv.device, dtype=torch.long
        )
        scores.append(keydiff_score_keys(kv[blocks, :, offsets, :256]))
    score_tensor = torch.stack(scores).float()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    probe_seconds = parent.setdefault("probe_seconds", {})
    probe_seconds["keydiff"] = probe_seconds.get("keydiff", 0.0) + seconds
    result = score_tensor.cpu().numpy()
    assert result.shape == (16, n, 4 // _tp_info()[1]) and result.dtype == np.float32
    parent["probe_scores"]["keydiff"] = result
    return result


def _gdn_layers(runner):
    cached = getattr(runner, "_kvc_gdn_layers", None)
    if cached is not None:
        return cached
    contexts = runner.compilation_config.static_forward_context
    groups = runner.kv_cache_config.kv_cache_groups
    name_to_gid = {
        name: gid
        for gid, group in enumerate(groups)
        for name in group.layer_names
    }
    found = {}
    for name, layer in contexts.items():
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        if match is None:
            continue
        layer_index = int(match.group(1))
        kv = getattr(layer, "kv_cache", None)
        if layer_index in LINEAR_LAYERS and isinstance(kv, (list, tuple)):
            found[layer_index] = (layer, name_to_gid[name])
    assert sorted(found) == LINEAR_LAYERS, (
        f"kvc expected GDN layers {LINEAR_LAYERS}, got {sorted(found)}"
    )
    cached = runner._kvc_gdn_layers = [
        (index, *found[index]) for index in LINEAR_LAYERS
    ]
    return cached


@torch.no_grad()
def _snapshot_gdn(runner, req_id, state):
    session_cfg = state.get("session")
    if session_cfg is None or session_cfg["op"] != "create":
        return
    session = WORKER_SESSIONS[session_cfg["key"]]
    snapshots = {}
    request = runner.requests[req_id]
    for layer_index, layer, gid in _gdn_layers(runner):
        block_ids = request.block_ids[gid]
        assert len(block_ids) == 1, (layer_index, gid, block_ids)
        index = block_ids[0]
        kv = layer.kv_cache
        snapshots[layer_index] = (kv[0][index].clone(), kv[1][index].clone())
    session["gdn"] = snapshots
    for fork in state["forks"]:
        WORKER_SESSIONS[fork["key"]]["gdn"] = {
            layer_index: (conv.clone(), ssm.clone())
            for layer_index, (conv, ssm) in snapshots.items()
        }


@torch.no_grad()
def _restore_gdn(runner, req_id, state):
    session = WORKER_SESSIONS[state["session"]["key"]]
    request = runner.requests[req_id]
    assert len(session["gdn"]) == 48
    for layer_index, layer, gid in _gdn_layers(runner):
        block_ids = request.block_ids[gid]
        assert len(block_ids) == 1, (layer_index, gid, block_ids)
        index = block_ids[0]
        snap_conv, snap_ssm = session["gdn"][layer_index]
        kv = layer.kv_cache
        kv[0][index].copy_(snap_conv)
        kv[1][index].copy_(snap_ssm)


def _load_keep(keep_from, state):
    assert isinstance(keep_from, dict) and "path" in keep_from, (
        "kvc keep_from requires path"
    )
    with np.load(keep_from["path"]) as source:
        if "key" in keep_from:
            assert state["budget"] == "flat", (
                "rectangular keep_from is supported only for flat budgets"
            )
            keep = source[keep_from["key"]]
            expected = (16, 4, state["K"])
            assert keep.dtype == np.int32 and keep.shape == expected, (
                f"invalid keep_from shape/dtype: {keep.shape} {keep.dtype}"
            )
            arrays = [keep[fi] for fi in range(16)]
        else:
            keys = [f"keep_L{fi}" for fi in range(16)]
            assert all(key in source for key in keys), (
                f"kvc keep_from requires keys {keys}"
            )
            arrays = [source[key] for key in keys]

    out = []
    prefix = np.arange(state["prot"], dtype=np.int32)
    for fi, array in enumerate(arrays):
        expected = (4, state["K_layers"][fi])
        assert array.dtype == np.int32 and array.shape == expected, (
            f"invalid keep_L{fi} shape/dtype: {array.shape} {array.dtype}"
        )
        assert np.all((0 <= array) & (array < state["n"])), (
            f"keep_L{fi} positions out of range"
        )
        assert np.all(np.diff(array, axis=1) > 0), (
            f"keep_L{fi} positions must be sorted and unique"
        )
        assert np.all(array[:, : state["prot"]] == prefix), (
            f"keep_L{fi} does not preserve protected prefix"
        )
        out.append(
            [array[head].astype(np.int64, copy=False) for head in range(
                _tp_info()[0] * (4 // _tp_info()[1]),
                (_tp_info()[0] + 1) * (4 // _tp_info()[1]),
            )]
        )
    return out


@torch.no_grad()
def gather_rows(kv, row_src, keep_head, row_dst, block_size):
    row_src = np.asarray(row_src)
    row_dst = np.asarray(row_dst)
    for head, kept in enumerate(keep_head):
        kept = np.asarray(kept, dtype=np.int64)
        destinations = np.arange(len(kept), dtype=np.int64)
        src_blocks = torch.as_tensor(
            row_src[kept // block_size], device=kv.device, dtype=torch.long
        )
        src_offsets = torch.as_tensor(
            kept % block_size, device=kv.device, dtype=torch.long
        )
        dst_blocks = torch.as_tensor(
            row_dst[destinations // block_size], device=kv.device, dtype=torch.long
        )
        dst_offsets = torch.as_tensor(
            destinations % block_size, device=kv.device, dtype=torch.long
        )
        tmp = kv[src_blocks, head, src_offsets, :]
        kv[dst_blocks, head, dst_offsets, :] = tmp


def gqa_mean(scores):
    assert scores.ndim == 3 and scores.shape[1] in (6, 12, 24)
    return scores.reshape(scores.shape[0], -1, 6, scores.shape[2]).mean(2).permute(0, 2, 1)


def snapkv_pool_scores(scores):
    n = scores.shape[-1]
    pooled = F.max_pool1d(scores.reshape(-1, 1, n), 7, stride=1, padding=3)
    return gqa_mean(pooled.reshape_as(scores) / 32)


@torch.no_grad()
def probe_chunk_scores(query, cached_keys, new_keys, start, n, tile=128):
    """SnapKV observation-window contribution for one context chunk."""
    count, heads, dim = query.shape
    kv_heads = heads // 6
    assert heads in (6, 12, 24) and dim == 256 and cached_keys.shape == (start, kv_heads, 256)
    assert new_keys.shape == (count, kv_heads, 256) and 0 < tile <= 128
    visible = start + count
    snap = torch.zeros((heads, visible), dtype=torch.float32, device=query.device)
    if visible <= n - 32:
        return snap
    keys = torch.cat((cached_keys, new_keys), 0).permute(1, 0, 2)
    grouped = query.reshape(count, kv_heads, 6, 256).permute(1, 2, 0, 3)
    for lo in range(0, count, tile):
        hi = min(count, lo + tile)
        act_lo = max(lo, n - 32 - start)
        if act_lo >= hi:
            continue
        t = hi - act_lo
        vis_hi = start + hi
        logits = torch.matmul(
            grouped[:, :, act_lo:hi], keys[:, :vis_hi].transpose(-2, -1)[:, None]
        ).float() / 16.0
        tri = torch.ones(t, t, dtype=torch.bool, device=query.device).triu(1)
        logits[..., start + act_lo : vis_hi].masked_fill_(tri[None, None], -torch.inf)
        probs = torch.softmax(logits, dim=-1)
        snap[:, :vis_hi].add_(probs.sum(2).reshape(heads, vis_hi))
    return snap


@torch.no_grad()
def kvzip_chunk_scores(query, sink_keys, target_keys, own_prev_keys, new_keys, tile=128):
    """Accepted restricted-denominator KVzip s1 scores for one scheduled chunk."""
    count, heads, dim = query.shape
    kv_heads = heads // 6
    assert heads in (6, 12, 24) and dim == 256 and new_keys.shape == (count, kv_heads, 256)
    target = target_keys.shape[0]
    own_prev = own_prev_keys.shape[0]
    assert all(keys.shape[1:] == (kv_heads, 256) for keys in (sink_keys, target_keys, own_prev_keys))
    keys = torch.cat((sink_keys, target_keys, own_prev_keys, new_keys), 0)
    keys = keys.permute(1, 0, 2)
    grouped = query.reshape(count, kv_heads, 6, 256).permute(1, 2, 0, 3)
    result = torch.zeros((kv_heads, target), dtype=torch.float32, device=query.device)
    own_base = sink_keys.shape[0] + target
    for lo in range(0, count, tile):
        hi = min(count, lo + tile)
        t = hi - lo
        k_hi = own_base + own_prev + hi
        logits = torch.matmul(
            grouped[:, :, lo:hi], keys[:, :k_hi].transpose(-2, -1)[:, None]
        ).float() / 16.0
        tri = torch.ones(t, t, dtype=torch.bool, device=query.device).triu(1)
        logits[..., own_base + own_prev + lo :].masked_fill_(
            tri[None, None], -torch.inf
        )
        probs = torch.softmax(logits, dim=-1)[..., sink_keys.shape[0] : own_base]
        result = torch.maximum(result, probs.amax(dim=(1, 2)))
    return result


def _cached_keys(runner, layer, gid, req_id, start, end):
    if start == end:
        return layer.kv_cache.new_empty((0, layer.kv_cache.shape[1], 256))
    req_index = runner.input_batch.req_id_to_index[req_id]
    bt = runner.input_batch.block_table[gid]
    assert bt.blocks_per_kv_block == 1
    positions = np.arange(start, end, dtype=np.int64)
    row_count = int(bt.num_blocks_per_row[req_index])
    row = bt.block_table.np[req_index, :row_count]
    assert positions[-1] // bt.block_size < row_count
    blocks = torch.as_tensor(
        row[positions // bt.block_size], device=layer.kv_cache.device, dtype=torch.long
    )
    offsets = torch.as_tensor(
        positions % bt.block_size, device=layer.kv_cache.device, dtype=torch.long
    )
    return layer.kv_cache[blocks, :, offsets, :256]


@torch.no_grad()
def _probe_attention(layer, fi, gid, query, key):
    ctx = _CTX
    if ctx is None or not ctx["prefill_segments"]:
        return
    if query.shape[0] != sum(count for _, _, _, count in ctx["prefill_segments"]):
        return
    states = _worker_states(ctx["runner"])
    kv_heads = layer.kv_cache.shape[1]
    query_heads = 6 * kv_heads
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        probe = state.get("probe") if state is not None else None
        if probe is None:
            continue
        if isinstance(probe, list):
            if start >= state["n"]:
                continue
            count = min(count, state["n"] - start)
            if "snapkv" not in probe or start + count <= state["n"] - 32:
                continue
            q = query[offset : offset + count].reshape(count, query_heads, 256)
            k_new = key[offset : offset + count].reshape(count, kv_heads, 256)
            cached = _cached_keys(ctx["runner"], layer, gid, req_id, 0, start)
            torch.cuda.synchronize()
            started = time.perf_counter()
            snap = probe_chunk_scores(
                q, cached, k_new, start, state["n"], tile=128
            )
            torch.cuda.synchronize()
            probe_sec = state.setdefault("_probe_seconds", {})
            probe_sec["snapkv"] = probe_sec.get("snapkv", 0.0) + (
                time.perf_counter() - started
            )
            visible = start + count
            raw = state.setdefault("_probe_snap", {})
            raw.setdefault(fi, torch.zeros((query_heads, state["n"]), device=q.device))[
                :, :visible
            ].add_(snap)
            continue

        item = probe["kvzip"]
        prompt_len = len(ctx["runner"].requests[req_id].prompt_token_ids)
        if start < state["n"] or start >= prompt_len:
            continue
        count = min(count, prompt_len - start)
        q = query[offset : offset + count].reshape(count, query_heads, 256)
        k_new = key[offset : offset + count].reshape(count, kv_heads, 256)
        s, e, sink = (item[name] for name in ("start", "end", "sink"))
        sink_keys = _cached_keys(ctx["runner"], layer, gid, req_id, 0, sink)
        target_keys = _cached_keys(ctx["runner"], layer, gid, req_id, s, e)
        own_prev = _cached_keys(ctx["runner"], layer, gid, req_id, state["n"], start)
        torch.cuda.synchronize()
        started = time.perf_counter()
        scores = kvzip_chunk_scores(q, sink_keys, target_keys, own_prev, k_new)
        torch.cuda.synchronize()
        session = WORKER_SESSIONS[state["session"]["key"]]
        session["probe_seconds"]["kvzip"] += time.perf_counter() - started
        stored = session["probe_scores"].get("kvzip")
        if stored is None:
            stored = session["probe_scores"]["kvzip"] = torch.zeros(
                (16, state["n"], kv_heads), dtype=torch.float32, device=q.device
            )
        target = stored[fi, s:e]
        target.copy_(torch.maximum(target, scores.transpose(0, 1)))
        if fi == 15 and start + count == prompt_len and not state.get("_kvzip_covered"):
            coverage = session.get("kvzip_coverage")
            if coverage is None:
                coverage = session["kvzip_coverage"] = np.zeros(
                    state["n"], dtype=np.uint8
                )
            coverage[s:e] += 1
            state["_kvzip_covered"] = True


@torch.no_grad()
def _probe_kvzap(fi, args, kwargs):
    ctx = _CTX
    if ctx is None or not ctx.get("has_kvzap_prefill") or not ctx["prefill_segments"]:
        return
    hidden = kwargs.get("hidden_states") if kwargs else None
    if hidden is None:
        tensors = [a for a in args if torch.is_tensor(a) and a.is_floating_point()]
        assert len(tensors) == 1, (
            f"kvc kvzap expected 1 floating tensor in self_attn args, got {[t.shape for t in tensors]}"
        )
        hidden = tensors[0]
    if hidden.dim() == 3 and hidden.shape[0] == 1:
        hidden = hidden[0]
    expected_tokens = sum(count for _, _, _, count in ctx["prefill_segments"])
    if hidden.shape[0] != expected_tokens:
        return
    rank, size = _tp_info()
    local_kv = 4 // size
    head_start = rank * local_kv
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        probe = state.get("probe") if state is not None else None
        if not isinstance(probe, list) or "kvzap" not in probe or start >= state["n"]:
            continue
        count = min(count, state["n"] - start)
        if count <= 0:
            continue
        h_seg = hidden[offset : offset + count]
        torch.cuda.synchronize()
        started = time.perf_counter()
        sc = kvzap_chunk_scores(h_seg, fi, head_start=head_start, num_kv_heads=local_kv)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        probe_sec = state.setdefault("_probe_seconds", {})
        probe_sec["kvzap"] = probe_sec.get("kvzap", 0.0) + elapsed
        buf = state.setdefault("_probe_kvzap", {})
        dst = buf.get(fi)
        if dst is None:
            dst = buf[fi] = torch.empty(
                (state["n"], local_kv), dtype=torch.float32, device=h_seg.device
            )
            state.setdefault("_kvzap_seen", np.zeros((16, state["n"]), dtype=np.bool_))
        dst[start : start + count].copy_(sc)
        state["_kvzap_seen"][fi, start : start + count] = True


@torch.no_grad()
def _finalize_probe_scores(state):
    probe = state.get("probe")
    if not isinstance(probe, list):
        return
    session = WORKER_SESSIONS[state["session"]["key"]]
    if "snapkv" in probe:
        assert sorted(state.get("_probe_snap", {})) == list(range(16))
        raw = torch.stack([state["_probe_snap"][fi] for fi in range(16)])
        session["probe_scores"]["snapkv_qa"] = snapkv_pool_scores(raw).cpu().numpy()
    if "kvzap" in probe:
        seen = state.get("_kvzap_seen")
        assert seen is not None and np.all(seen), "incomplete kvzap prefill capture"
        assert sorted(state.get("_probe_kvzap", {})) == list(range(16))
        session["probe_scores"]["kvzap"] = torch.stack(
            [state["_probe_kvzap"][fi] for fi in range(16)]
        ).cpu().numpy()
    for name, seconds in state.get("_probe_seconds", {}).items():
        session["probe_seconds"][name] = session["probe_seconds"].get(name, 0.0) + seconds
    for name in ("_probe_snap", "_probe_kvzap", "_kvzap_seen", "_probe_seconds"):
        state.pop(name, None)


def _score_array(scores):
    return scores.float().cpu().numpy() if torch.is_tensor(scores) else np.asarray(scores)


def _global_scores(scores, device):
    # KVzip's global top-B allocation and full-head diagnostic dumps need all
    # heads. Gather one layer at a time; stored probe scores remain rank-local.
    if _tp_info()[1] == 1:
        return _score_array(scores)
    if torch.is_tensor(scores):
        scores = scores.float()
    return np.stack([
        _gather_heads(torch.as_tensor(layer, device=device).contiguous(), dim=1).cpu().numpy()
        for layer in scores
    ])


def _fork_keep(scores, n, prot, p, budget, K_layers=None, device=None):
    array = _score_array(scores)
    assert array.shape == (16, n, 4 // _tp_info()[1]), f"invalid fork score shape {array.shape}"
    if K_layers is not None:
        E_layers = [n - value for value in K_layers]
    elif is_score_budget(budget):
        K_layers, E_layers = score_budget_layers(budget, _global_scores(scores, device), n, prot, p)
    else:
        K_layers, E_layers = budget_layers(n, prot, p, budget)
    return K_layers, E_layers, select_keep(array, n, prot, K_layers)


def _scores_for_fork(runner, parent, fork):
    if "scores" in fork:
        scores = fork["scores"]
        if not torch.is_tensor(scores):
            scores = np.asarray(scores)
        assert scores.shape == (16, parent["n"], 4), f"invalid fork score shape {scores.shape}"
        rank, size = _tp_info()
        return scores[..., rank * (4 // size) : (rank + 1) * (4 // size)]
    method = fork["method"]
    if method == "triattention" and method not in parent["probe_scores"]:
        triattention_scores(runner, parent)
    if method == "keydiff" and method not in parent["probe_scores"]:
        keydiff_scores(runner, parent)
    assert method in parent["probe_scores"], f"missing probe scores {method!r}"
    if method == "kvzip":
        coverage = parent.get("kvzip_coverage")
        assert coverage is not None and np.all(coverage == 1), "incomplete kvzip coverage"
    return parent["probe_scores"][method]


@torch.no_grad()
def fork_scores_worker(worker, parent_key, fork):
    """Return global-budget agreement from every rank and full scores from rank 0."""
    validate_fork(fork)
    assert is_score_budget(fork["budget"])
    parent = WORKER_SESSIONS[parent_key]
    scores = _scores_for_fork(worker.model_runner, parent, fork)
    gathered = _global_scores(scores, worker.model_runner.device)
    K, E = score_budget_layers(fork["budget"], gathered, parent["n"], parent["prot"], float(fork["p"]))
    return {"K_layers": K, "E_layers": E, "scores": gathered if _tp_info()[0] == 0 else None}


def _keep_arrays(keep, device):
    # Selection stays local. Gather IDs only to preserve the four-head stats /
    # dump format; these gathered IDs never drive another rank's compaction.
    if _tp_info()[1] == 1:
        return [np.asarray(row, dtype=np.int32) for row in keep]
    return [
        _gather_heads(torch.as_tensor(np.asarray(row, dtype=np.int32), device=device), dim=0)
        .cpu().numpy()
        for row in keep
    ]


@torch.no_grad()
def _copy_fork(runner, parent_key, fork, scores):
    parent = WORKER_SESSIONS[parent_key]
    K, E, keep = _fork_keep(
        scores, parent["n"], parent["prot"], float(fork["p"]), fork["budget"],
        K_layers=fork["K_layers"],
    )
    assert E == fork["E_layers"]
    assert all(parent["prot"] <= k <= parent["n"] and k >= 1 for k in K)
    started = time.perf_counter()
    layers = _full_attention_layers(runner)
    assert set(fork["block_ids"]) == {gid for _, _, gid in layers}
    blocks_per_layer = []
    try:
        for fi, (_, layer, gid) in enumerate(layers):
            kv = layer.kv_cache
            block_size = kv.shape[2]
            assert kv.dim() == 4 and tuple(kv.shape[1::2]) == (4 // _tp_info()[1], 512)
            row_src = parent["block_ids"][gid]
            row_dst = fork["block_ids"][gid]
            assert len(row_src) == -(-parent["n"] // block_size)
            assert len(row_dst) == -(-K[fi] // block_size)
            assert not set(row_src) & set(row_dst), "kvc fork must use distinct physical blocks"
            blocks_per_layer.append(len(row_dst))
            gather_rows(kv, row_src, keep[fi], row_dst, block_size)
        torch.cuda.synchronize()
        session = _new_session({**parent, **fork}, {
            gid: list(ids) for gid, ids in fork["block_ids"].items()
        })
        session["parent"] = parent_key
        session["gdn"] = {
            layer_index: (conv.clone(), ssm.clone())
            for layer_index, (conv, ssm) in parent["gdn"].items()
        }
        WORKER_SESSIONS[fork["key"]] = session
    except BaseException:
        # Finish any enqueued writes before the engine recycles destination IDs.
        torch.cuda.synchronize()
        raise
    result = {
        "n": parent["n"], "K_layers": list(K), "E_layers": list(E),
        "blocks_per_layer": blocks_per_layer,
        "gather_seconds": time.perf_counter() - started,
    }
    if fork.get("dump"):
        keep_arrays = _keep_arrays(keep, runner.device)
        if _tp_info()[0] == 0:
            np.savez(fork["dump"], **{
                "n": parent["n"], "prot": parent["prot"], "p": fork["p"],
                "budget": np.asarray(fork["budget"]),
                "K_layers": np.asarray(K, dtype=np.int64),
                "E_layers": np.asarray(E, dtype=np.int64),
                "blocks_per_layer": np.asarray(blocks_per_layer, dtype=np.int64),
                **{f"keep_L{fi}": row for fi, row in enumerate(keep_arrays)},
            })
    return result


@torch.no_grad()
def fork_session_worker(worker, parent_key, forks):
    """Copy each rank's KV/GDN slice into engine-allocated child block IDs."""
    parent = WORKER_SESSIONS[parent_key]
    assert all(value == 0 for value in parent["E_layers"]), (
        "kvc fork_session requires a full p=1.0 parent"
    )
    assert len(parent["gdn"]) == 48, f"kvc worker session {parent_key!r} is not ready"
    output = {}
    for fork in forks:
        validate_fork(fork)
        assert fork["key"] not in WORKER_SESSIONS
        scores = _scores_for_fork(worker.model_runner, parent, fork)
        output[fork["key"]] = _copy_fork(worker.model_runner, parent_key, fork, scores)
    return output


@torch.no_grad()
def _compact_request(runner, req_id, state):
    torch.cuda.synchronize()
    if "feats" not in state:
        raise RuntimeError(f"kvc request {req_id} has no recorded GDN features")
    missing = np.argwhere(~state["seen"])
    if missing.size:
        raise RuntimeError(
            f"kvc request {req_id} has missing GDN features, first entries "
            f"{missing[:8].tolist()}"
        )
    layers = _full_attention_layers(runner)
    _finalize_probe_scores(state)
    score_started = time.perf_counter()
    first_kv = layers[0][1].kv_cache
    if isinstance(first_kv, (list, tuple)):
        raise RuntimeError("kvc expected an attention KV tensor, got state tensors")
    session_cfg = state.get("session")
    store_umax = (
        session_cfg is not None
        and session_cfg["op"] == "create"
        and state["p"] == 1.0
    )
    scores = None
    if state["keep_from"] is None or state["forks"] or store_umax:
        rank, size = _tp_info()
        scores = scorer_scores(
            state["feats"], state["n"], first_kv.device,
            head_start=rank * (4 // size), num_kv_heads=4 // size,
        )
    if state["keep_from"] is None:
        keep = select_keep(
            scores, state["n"], state["prot"], state["K_layers"]
        )
    else:
        keep = _load_keep(state["keep_from"], state)
    assert all(
        len(keep[fi][head]) == state["K_layers"][fi]
        for fi in range(16)
        for head in range(4 // _tp_info()[1])
    )
    score_seconds = time.perf_counter() - score_started
    if store_umax:
        WORKER_SESSIONS[session_cfg["key"]]["probe_scores"]["umax"] = scores

    compact_started = time.perf_counter()
    req_index = runner.input_batch.req_id_to_index[req_id]
    gids = [gid for _, _, gid in layers]
    assert len(set(gids)) == 16, f"kvc expected 16 attention groups, got {gids}"
    fork_stats = {}
    if session_cfg is not None and session_cfg["op"] == "create":
        # Capture the complete parent rows at the context boundary, before any
        # query writes or compaction; initial request rows may have been chunked.
        WORKER_SESSIONS[session_cfg["key"]]["block_ids"] = {
            gid: list(runner.requests[req_id].block_ids[gid]) for gid in gids
        }
    for fork in state["forks"]:
        result = _copy_fork(runner, session_cfg["key"], fork, scores)
        fork_stats[fork["key"]] = {
            field: result[field] for field in ("K_layers", "blocks_per_layer", "gather_seconds")
        }

    blocks_before_layers = []
    blocks_after_layers = []
    for fi, (_, layer, gid) in enumerate(layers):
        bt = runner.input_batch.block_table[gid]
        assert bt.blocks_per_kv_block == 1
        block_size = bt.block_size
        row_count = int(bt.num_blocks_per_row[req_index])
        assert row_count == -(-state["n"] // block_size), (
            f"kvc L{fi} blocks before {row_count} != "
            f"ceil({state['n']} / {block_size})"
        )
        blocks_before_layers.append(row_count)
        row = bt.block_table.np[req_index, :row_count].copy()
        kv = layer.kv_cache
        if isinstance(kv, (list, tuple)):
            raise RuntimeError("kvc expected an attention KV tensor, got state tensors")
        assert kv.dim() == 4 and tuple(kv.shape[1:]) == (4 // _tp_info()[1], block_size, 512), (
            f"kvc unexpected KV shape {tuple(kv.shape)} for block size {block_size}"
        )
        K_layer = state["K_layers"][fi]
        gather_rows(kv, row, keep[fi], row, block_size)

        new_count = -(-K_layer // block_size)
        bt.block_table.np[req_index, new_count:row_count] = 0
        bt.num_blocks_per_row[req_index] = new_count
        req_block_ids = runner.requests[req_id].block_ids[gid]
        del req_block_ids[new_count:]
        assert int(bt.num_blocks_per_row[req_index]) == new_count
        assert len(req_block_ids) == new_count
        blocks_after_layers.append(new_count)
        if session_cfg is not None and session_cfg["op"] == "create":
            WORKER_SESSIONS[session_cfg["key"]]["block_ids"][gid] = list(req_block_ids)

    torch.cuda.synchronize()
    compact_seconds = time.perf_counter() - compact_started

    keep_arrays = _keep_arrays(keep, runner.device)
    keep_lists = [array.tolist() for array in keep_arrays]
    stats = {
        "n": state["n"],
        "prot": state["prot"],
        "p": state["p"],
        "K": state["K"],
        "E": state["E"],
        "blocks_before": max(blocks_before_layers),
        "blocks_after": max(blocks_after_layers),
        "K_layers": state["K_layers"],
        "E_layers": state["E_layers"],
        "blocks_after_layers": blocks_after_layers,
        "budget": state["budget"],
        "score_seconds": score_seconds,
        "compact_seconds": compact_seconds,
        "feats_shape": list(state["feats"].shape),
    }
    if state.get("session") is not None:
        stats["session"] = dict(state["session"])
        session = WORKER_SESSIONS[state["session"]["key"]]
        stats["probe_seconds"] = dict(session["probe_seconds"])
    if state["forks"]:
        stats["forks"] = fork_stats
    for fi, values in enumerate(keep_lists):
        stats[f"keep_L{fi}"] = values
    if state["budget"] == "flat":
        stats["keep"] = keep_lists
    _record_stats(req_id, state, stats)

    dump_scores = _global_scores(scores, runner.device) if state["dump"] and scores is not None else None
    if state["dump"] and _tp_info()[0] == 0:
        feats_fp16 = state["feats"].cpu().numpy()
        dump = {
            "n": state["n"],
            "prot": state["prot"],
            "p": state["p"],
            "K": state["K"],
            "E": state["E"],
            "blocks_before": stats["blocks_before"],
            "blocks_after": stats["blocks_after"],
            "K_layers": np.asarray(state["K_layers"], dtype=np.int64),
            "E_layers": np.asarray(state["E_layers"], dtype=np.int64),
            "blocks_after_layers": np.asarray(
                blocks_after_layers, dtype=np.int64
            ),
            "budget": np.asarray(state["budget"]),
            "score_seconds": score_seconds,
            "compact_seconds": compact_seconds,
            "feats_shape": np.asarray(feats_fp16.shape),
            "feats": feats_fp16,
        }
        for fi, values in enumerate(keep_arrays):
            dump[f"keep_L{fi}"] = values
        if state["budget"] == "flat":
            dump["keep"] = np.asarray(keep_lists, dtype=np.int64)
        if scores is not None:
            dump["scores"] = dump_scores
        np.savez(state["dump"], **dump)

    state["compacted"] = True
    del state["feats"], state["seen"]


def patch_worker() -> None:
    import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn_module
    import vllm.v1.worker.gpu_model_runner as runner_module
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
    from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
    from vllm.v1.worker.block_table import MultiGroupBlockTable
    from vllm.v1.worker.gpu_model_runner import GPUModelRunner

    global _ORIGINAL_COMMON_METADATA
    _ORIGINAL_COMMON_METADATA = runner_module.CommonAttentionMetadata
    original_update_states = GPUModelRunner._update_states
    original_prepare = GPUModelRunner._prepare_inputs
    original_model_forward = GPUModelRunner._model_forward
    original_initialize_kv_cache = GPUModelRunner.initialize_kv_cache
    original_slot_mapping = MultiGroupBlockTable.compute_slot_mapping
    original_flash_build = FlashAttentionMetadataBuilder.build
    original_core = QwenGatedDeltaNetAttention._forward_core
    original_fused = gdn_module.fused_post_conv_prep

    def update_states(self, scheduler_output):
        result = original_update_states(self, scheduler_output)
        alive = set(self.requests)
        states = _worker_states(self)
        for req_id in list(states):
            if req_id not in alive:
                states.pop(req_id)
        for req_id, forks in getattr(scheduler_output, "_kvc_forks", {}).items():
            _request_state(self, req_id)["forks"] = forks
        return result

    def initialize_kv_cache(self, kv_cache_config, is_profiling=False):
        global _RUNNER
        result = original_initialize_kv_cache(
            self, kv_cache_config, is_profiling=is_profiling
        )
        builder_layers = {}
        attention_gids = {}
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            assert len(group.layer_names) == 1, (
                f"kvc requires one layer per KV group, got {group.layer_names}"
            )
            match = re.search(
                r"(?:^|\.)layers\.(\d+)(?:\.|$)", group.layer_names[0]
            )
            assert match is not None, (
                f"kvc cannot parse layer {group.layer_names[0]}"
            )
            layer_index = int(match.group(1))
            if layer_index not in FULL_LAYERS:
                continue
            fi = FULL_LAYERS.index(layer_index)
            attention_gids[gid] = fi
            for attn_group in self.attn_groups[gid]:
                for builder in attn_group.metadata_builders:
                    assert isinstance(builder, FlashAttentionMetadataBuilder), (
                        f"kvc expected FlashAttention builder for layer "
                        f"{layer_index}, got {type(builder)}"
                    )
                    builder.supports_update_block_table = False
                    builder_layers[builder] = fi
        assert sorted(attention_gids.values()) == list(range(16)), (
            f"kvc expected 16 attention groups, got {attention_gids}"
        )
        self._kvc_builder_layers = builder_layers
        self._kvc_attention_gids = attention_gids
        _RUNNER = self
        for fi, (_, layer, gid) in enumerate(_full_attention_layers(self)):
            if getattr(layer, "_kvc_probe_wrapped", False):
                continue
            original_forward = layer.forward

            def attention_forward(
                layer_self,
                query,
                key,
                value,
                *args,
                _original=original_forward,
                _fi=fi,
                _gid=gid,
                **kwargs,
            ):
                _probe_attention(layer_self, _fi, _gid, query, key)
                return _original(query, key, value, *args, **kwargs)

            layer.forward = types.MethodType(attention_forward, layer)
            layer._kvc_probe_wrapped = True
        model = getattr(self, "model", None)
        if model is not None and hasattr(model, "named_modules"):
            attn_modules = {}
            for mod_name, mod in model.named_modules():
                m_attn = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn$", mod_name)
                if m_attn is not None and int(m_attn.group(1)) in FULL_LAYERS:
                    attn_modules[int(m_attn.group(1))] = mod
            if attn_modules:
                assert sorted(attn_modules) == FULL_LAYERS, (
                    f"kvc expected 16 self_attn modules, got {sorted(attn_modules)}"
                )
                for fi, layer_index in enumerate(FULL_LAYERS):
                    mod = attn_modules[layer_index]
                    if getattr(mod, "_kvc_kvzap_hooked", False):
                        continue

                    def kvzap_pre_hook(_mod, args, kwargs, _fi=fi):
                        _probe_kvzap(_fi, args, kwargs)

                    mod.register_forward_pre_hook(kvzap_pre_hook, with_kwargs=True)
                    mod._kvc_kvzap_hooked = True
        return result

    def prepare(self, scheduler_output, num_scheduled_tokens):
        global _CTX
        num_reqs = self.input_batch.num_reqs
        req_ids = list(self.input_batch.req_ids[:num_reqs])
        states = _worker_states(self)
        any_kvc = False
        for req_id in req_ids:
            if _request_state(self, req_id) is not None:
                any_kvc = True
        if not any_kvc:
            _CTX = None
            return original_prepare(self, scheduler_output, num_scheduled_tokens)

        scheduled = np.asarray(num_scheduled_tokens[:num_reqs], dtype=np.int64)
        computed = self.input_batch.num_computed_tokens_cpu[:num_reqs].astype(
            np.int64, copy=True
        )
        e_req_layers = np.zeros((16, num_reqs), dtype=np.int32)
        boundaries = []
        prefill_segments = []
        prefill_offset = 0
        has_kvc_prefill = False
        for i, req_id in enumerate(req_ids):
            state = states.get(req_id)
            if state is not None:
                session_cfg = state.get("session")
                if (
                    session_cfg is not None
                    and session_cfg["op"] == "reuse"
                    and not state["gdn_restored"]
                ):
                    assert computed[i] == state["n"]
                    _restore_gdn(self, req_id, state)
                    state["gdn_restored"] = True
                    query_tokens = len(self.requests[req_id].prompt_token_ids) - state["n"]
                    _record_stats(req_id, state, {
                        "session": dict(session_cfg),
                        "n": state["n"],
                        "prot": state["prot"],
                        "p": state["p"],
                        "budget": state["budget"],
                        "K_layers": list(state["K_layers"]),
                        "E_layers": list(state["E_layers"]),
                        "query_tokens": query_tokens,
                        "first_step_scheduled_tokens": int(scheduled[i]),
                    })
                if state["compacted"]:
                    e_req_layers[:, i] = state["E_layers"]
                if (
                    not state["compacted"]
                    and computed[i] + scheduled[i] == state["n"]
                ):
                    boundaries.append(req_id)
            if scheduled[i] > 1:
                prefill_segments.append(
                    (prefill_offset, req_id, int(computed[i]), int(scheduled[i]))
                )
                if state is not None and computed[i] < state["n"]:
                    has_kvc_prefill = True
                prefill_offset += int(scheduled[i])

        has_kvzap_prefill = any(
            states.get(req_id) is not None
            and isinstance(states[req_id].get("probe"), list)
            and "kvzap" in states[req_id]["probe"]
            and computed[i] < states[req_id]["n"]
            for i, req_id in enumerate(req_ids)
        )

        e_req = e_req_layers.min(axis=0)
        has_compacted = bool(e_req_layers.any())
        e_req_cpu = torch.as_tensor(e_req, dtype=torch.int32)
        e_req_layers_cpu = torch.as_tensor(e_req_layers, dtype=torch.int32)
        self._kvc_e_req_gpu[:num_reqs].copy_(e_req_cpu, non_blocking=True)
        self._kvc_e_req_layers_gpu[:, :num_reqs].copy_(
            e_req_layers_cpu, non_blocking=True
        )
        if has_compacted:
            total = int(scheduled.sum())
            repeated = np.repeat(e_req.astype(np.int64), scheduled)
            repeated_layers = np.repeat(
                e_req_layers.astype(np.int64), scheduled, axis=1
            )
            self._kvc_e_tok[:total].copy_(
                torch.as_tensor(repeated, dtype=torch.int64), non_blocking=True
            )
            self._kvc_e_tok_layers[:, :total].copy_(
                torch.as_tensor(repeated_layers, dtype=torch.int64),
                non_blocking=True,
            )

        logical_seq_lens = computed + scheduled
        reduced_seq_lens = (logical_seq_lens - e_req).astype(np.int64).tolist()
        reduced_seq_lens_layers = [
            (logical_seq_lens - e_req_layers[fi]).astype(np.int64).tolist()
            for fi in range(16)
        ]
        _CTX = {
            "runner": self,
            "num_reqs": num_reqs,
            "req_ids": req_ids,
            "e_req_cpu": e_req_cpu,
            "e_req_gpu": self._kvc_e_req_gpu[:num_reqs],
            "e_req_layers_cpu": e_req_layers_cpu,
            "e_req_layers_gpu": self._kvc_e_req_layers_gpu[:, :num_reqs],
            "e_tok": self._kvc_e_tok,
            "e_tok_layers": self._kvc_e_tok_layers,
            "has_compacted": has_compacted,
            "boundaries": boundaries,
            "prefill_segments": prefill_segments,
            "has_kvc_prefill": has_kvc_prefill,
            "has_kvzap_prefill": has_kvzap_prefill,
            "reduced_seq_lens": reduced_seq_lens,
            "reduced_seq_lens_layers": reduced_seq_lens_layers,
        }
        try:
            return original_prepare(self, scheduler_output, num_scheduled_tokens)
        except BaseException:
            _CTX = None
            raise

    def slot_mapping(self, num_reqs, query_start_loc, positions):
        ctx = _CTX
        if ctx is None or not ctx["has_compacted"]:
            return original_slot_mapping(
                self, num_reqs, query_start_loc, positions
            )
        attention_gids = ctx["runner"]._kvc_attention_gids
        for gid, block_table in enumerate(self.block_tables):
            fi = attention_gids.get(gid)
            e_tok = (
                ctx["e_tok_layers"][fi] if fi is not None else ctx["e_tok"]
            )
            block_table.compute_slot_mapping(
                num_reqs,
                query_start_loc,
                positions - e_tok[: positions.shape[0]],
            )

    def flash_build(
        self,
        common_prefix_len,
        common_attn_metadata,
        fast_build=False,
    ):
        ctx = _CTX
        if ctx is not None and ctx["has_compacted"]:
            fi = ctx["runner"]._kvc_builder_layers.get(self)
            if fi is not None:
                runner = ctx["runner"]
                seq_lens = common_attn_metadata.seq_lens
                buf = runner._kvc_seq_lens_layers_buffer[
                    fi, : seq_lens.shape[0]
                ]
                buf.copy_(seq_lens)
                delta_gpu = (
                    ctx["e_req_layers_gpu"][fi] - ctx["e_req_gpu"]
                )
                buf[: ctx["num_reqs"]].sub_(delta_gpu)

                seq_lens_cpu = common_attn_metadata._seq_lens_cpu
                delta_cpu = (
                    ctx["e_req_layers_cpu"][fi] - ctx["e_req_cpu"]
                )
                if seq_lens_cpu is not None:
                    seq_lens_cpu = seq_lens_cpu.clone()
                    seq_lens_cpu[: ctx["num_reqs"]].sub_(delta_cpu)

                upper = common_attn_metadata.seq_lens_cpu_upper_bound
                if upper is not None:
                    upper = upper.clone()
                    upper[: ctx["num_reqs"]].sub_(delta_cpu)

                common_attn_metadata = common_attn_metadata.replace(
                    seq_lens=buf,
                    _seq_lens_cpu=seq_lens_cpu,
                    seq_lens_cpu_upper_bound=upper,
                    max_seq_len=max(ctx["reduced_seq_lens_layers"][fi]),
                    _num_computed_tokens_cache=None,
                )
        return original_flash_build(
            self,
            common_prefix_len,
            common_attn_metadata,
            fast_build=fast_build,
        )

    def core(self, *args, **kwargs):
        global _CURRENT_GDN_LAYER
        previous = _CURRENT_GDN_LAYER
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", self.prefix)
        _CURRENT_GDN_LAYER = int(match.group(1)) if match else None
        try:
            return original_core(self, *args, **kwargs)
        finally:
            _CURRENT_GDN_LAYER = previous

    def fused(*args, **kwargs):
        result = original_fused(*args, **kwargs)
        if _CURRENT_GDN_LAYER is not None:
            _stash_features(
                _CURRENT_GDN_LAYER,
                result[2],
                result[3],
                result[4],
            )
        return result

    def model_forward(self, *args, **kwargs):
        global _CTX
        try:
            result = original_model_forward(self, *args, **kwargs)
            ctx = _CTX
            if ctx is not None:
                for req_id in ctx["boundaries"]:
                    state = _worker_states(self)[req_id]
                    _compact_request(self, req_id, state)
                    _snapshot_gdn(self, req_id, state)
            return result
        finally:
            _CTX = None

    GPUModelRunner._update_states = update_states
    GPUModelRunner.initialize_kv_cache = initialize_kv_cache
    GPUModelRunner._prepare_inputs = prepare
    GPUModelRunner._model_forward = model_forward
    MultiGroupBlockTable.compute_slot_mapping = slot_mapping
    FlashAttentionMetadataBuilder.build = flash_build
    QwenGatedDeltaNetAttention._forward_core = core
    gdn_module.fused_post_conv_prep = fused
    runner_module.CommonAttentionMetadata = _common_attention_metadata
