import json
import os
import re
import time

import numpy as np
import torch

import vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn as gdn_module
import vllm.v1.worker.gpu.block_table as block_table_module
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
    QwenGatedDeltaNetAttention,
)
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
# Import the model module before qsa: qsa.py ends with `from . import model`, while model.py
# starts by doing `from .qsa import Qwen4ExpQSAAttention`. Once qsa is the module being
# initialized its class is not defined yet, so importing qsa first raises an ImportError.
# Going through model.py runs qsa.py to completion and leaves both names resolvable.
import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
import vllm.models.qwen4_exp.nvidia.qsa as qsa_module
from vllm.models.qwen4_exp.nvidia.qsa import Qwen4ExpQSAFlashAttentionImpl
from vllm.models.qwen4_exp.common.qsa_cache import QSAMetadataBuilder
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadataBuilder
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

from . import RECORDS, STATS, check_engine_config
from . import parallel
from .rpc import TRI_RECORDS
from .sessions import (
    WORKER_SESSIONS, _cache_layers, _recurrent_layers, _restore_recurrent,
    _snapshot_recurrent, gather_qsa_blocks, gather_rows,
)
from .loo import head_metrics, output_weight, sparse_loo
from .keydiff_math import layer_scores as keydiff_layer_scores
from .scorer import (
    FULL_LAYERS,
    LINEAR_LAYERS,
    NUM_GDN_HEADS,
    NUM_KV_HEADS,
    NUM_QUERY_HEADS,
    QSA_BLOCK_SIZE,
    SNAPKV_WINDOW,
    kvzap_chunk_scores,
    kvzip_layer_scores,
    paper_transfer_scores,
    parse_kvc,
    select_keep,
    snapkv_layer_scores,
)
from .tri_math import (
    pre_rope_pair_components,
    score_keys as triattention_score_keys,
)

_CTX = None
_CURRENT_GDN_LAYER = None
_TRI_STATS = {}
_RUNNER = None



def _record_stats(req_id, state, stats):
    """Store stats under the caller's key when supplied, else under the request id."""
    key = state.get("stats_key") or req_id
    STATS[str(key)] = stats

def _worker_states(runner):
    states = getattr(runner, "_q38_kvc_states", None)
    if states is None:
        states = runner._q38_kvc_states = {}
    return states


def _scores_requested(state, method):
    return method in state.get("probe", ()) or (
        state["method"] == method
        and any(k < state["n"] for k in state["K_layers"])
    )


@torch.no_grad()
def _stash_features(layer_index, value, g, beta):
    ctx = _CTX
    if ctx is None or not ctx["has_paper_prefill"]:
        return
    expected = sum(count for _, _, _, count in ctx["prefill_segments"])
    if value.shape[0] != expected:
        return
    assert value.shape[1] == parallel.local_heads(NUM_GDN_HEADS)
    linear_index = LINEAR_LAYERS.index(layer_index)
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        if (
            state is None
            or not (
                _scores_requested(state, "paper_transfer")
                or (state["record"] and state["record"]["features"])
            )
            or start >= state["n"]
        ):
            continue
        count = min(count, state["n"] - start)
        if count <= 0:
            continue
        end = offset + count
        if "feats" not in state:
            state["feats"] = torch.empty(
                (len(LINEAR_LAYERS), state["n"], value.shape[1], 3),
                dtype=torch.float16,
                device=value.device,
            )
            state["seen"] = np.zeros(
                (len(LINEAR_LAYERS), state["n"]), dtype=np.bool_
            )
        destination = state["feats"][linear_index, start : start + count]
        destination[..., 0].copy_(beta[offset:end].to(torch.float16))
        destination[..., 1].copy_(g[offset:end].to(torch.float16))
        destination[..., 2].copy_(
            value[offset:end].float().norm(dim=-1).to(torch.float16)
        )
        state["seen"][linear_index, start : start + count] = True


@torch.no_grad()
def _stash_gate(layer_name, gate):
    ctx = _CTX
    if ctx is None or not ctx["has_gate_capture"]:
        return
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    layer = int(match.group(1)) if match else None
    if layer not in FULL_LAYERS:
        return
    expected = sum(count for _, _, _, count in ctx["prefill_segments"])
    if gate.shape[0] != expected:
        return
    fi = FULL_LAYERS.index(layer)
    query_heads = parallel.local_heads(NUM_QUERY_HEADS)
    head_dim = gate.shape[1] // query_heads
    assert gate.shape[1] == query_heads * head_dim
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        capture = state is not None and (
            state["gate_dump"] is not None
            or (state["record"] and state["record"]["features"])
        )
        if not capture or start >= state["n"]:
            continue
        count = min(count, state["n"] - start)
        if count <= 0:
            continue
        end = offset + count
        if "gate_sum" not in state:
            state["gate_sum"] = torch.zeros(
                len(FULL_LAYERS), query_heads,
                dtype=torch.float32,
                device=gate.device,
            )
            state["gate_count"] = np.zeros(len(FULL_LAYERS), dtype=np.int64)
        values = torch.sigmoid(
            gate[offset:end].reshape(count, query_heads, head_dim).float()
        ).mean(2)
        state["gate_sum"][fi].add_(values.sum(0))
        state["gate_count"][fi] += count
        if state["record"] and state["record"]["gate_tokens"]:
            if "gate_tokens" not in state:
                state["gate_tokens"] = torch.empty(
                    len(FULL_LAYERS), state["n"], query_heads,
                    dtype=torch.float16,
                    device=gate.device,
                )
            state["gate_tokens"][fi, start : start + count].copy_(
                values.to(torch.float16)
            )


@torch.no_grad()
def _stash_snapkv_queries(layer_name, queries):
    ctx = _CTX
    if ctx is None or not ctx["has_snapkv_prefill"]:
        return
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    layer = int(match.group(1)) if match else None
    if layer not in FULL_LAYERS:
        return
    expected = sum(count for _, _, _, count in ctx["prefill_segments"])
    if queries.shape[0] != expected:
        return
    fi = FULL_LAYERS.index(layer)
    query_heads = parallel.local_heads(NUM_QUERY_HEADS)
    queries = queries.reshape(queries.shape[0], query_heads, -1)
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        if state is None or not _scores_requested(state, "snapkv"):
            continue
        window = min(SNAPKV_WINDOW, state["n"])
        first = state["n"] - window
        source_start = max(start, first)
        source_end = min(start + count, state["n"])
        if source_start >= source_end:
            continue
        if "snap_queries" not in state:
            state["snap_queries"] = torch.empty(
                len(FULL_LAYERS),
                window,
                query_heads,
                queries.shape[-1],
                dtype=queries.dtype,
                device=queries.device,
            )
            state["snap_seen"] = np.zeros(
                (len(FULL_LAYERS), window), dtype=np.bool_
            )
        src = offset + source_start - start
        dst = source_start - first
        size = source_end - source_start
        state["snap_queries"][fi, dst : dst + size].copy_(
            queries[src : src + size]
        )
        state["snap_seen"][fi, dst : dst + size] = True


@torch.no_grad()
def _stash_kvzap_scores(layer_name, hidden_states):
    ctx = _CTX
    if ctx is None or not ctx.get("has_kvzap_prefill"):
        return
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    layer = int(match.group(1)) if match else None
    if layer not in FULL_LAYERS:
        return
    if hidden_states.dim() == 3 and hidden_states.shape[0] == 1:
        hidden_states = hidden_states[0]
    expected = sum(count for _, _, _, count in ctx["prefill_segments"])
    if hidden_states.shape[0] != expected:
        return
    fi = FULL_LAYERS.index(layer)
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        if state is None or not _scores_requested(state, "kvzap") or start >= state["n"]:
            continue
        count = min(count, state["n"] - start)
        if count <= 0:
            continue
        h_seg = hidden_states[offset : offset + count]
        if parallel.rank_size()[0] == 0:
            torch.cuda.synchronize()
            started = time.perf_counter()
            sc = kvzap_chunk_scores(h_seg, fi)
            torch.cuda.synchronize()
            state["kvzap_seconds"] = state.get("kvzap_seconds", 0.0) + (
                time.perf_counter() - started
            )
            if "kvzap_scores" not in state:
                state["kvzap_scores"] = torch.empty(
                    (len(FULL_LAYERS), state["n"]),
                    dtype=torch.float32,
                    device=h_seg.device,
                )
            state["kvzap_scores"][fi, start : start + count].copy_(sc)
        if "kvzap_seen" not in state:
            state["kvzap_seen"] = np.zeros(
                (len(FULL_LAYERS), state["n"]), dtype=np.bool_
            )
        state["kvzap_seen"][fi, start : start + count] = True


@torch.no_grad()
def _stash_tri_calibration(layer_name, queries, positions):
    ctx = _CTX
    if ctx is None or not ctx["has_tri_calibration"]:
        return
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    layer = int(match.group(1)) if match else None
    if layer not in FULL_LAYERS:
        return
    expected = sum(count for _, _, _, count in ctx["prefill_segments"])
    if queries.shape[0] != expected or positions.shape[-1] != expected:
        return
    fi = FULL_LAYERS.index(layer)
    query_heads = parallel.local_heads(NUM_QUERY_HEADS)
    queries = queries.reshape(expected, query_heads, -1)
    states = _worker_states(ctx["runner"])
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        if state is None or state["tri_dump"] is None or start >= state["n"]:
            continue
        count = min(count, state["n"] - start)
        if count <= 0:
            continue
        q = queries[offset : offset + count]
        pos = positions[..., offset : offset + count]
        components = pre_rope_pair_components if query_heads == NUM_QUERY_HEADS else parallel.tri_pair_components
        real, imag = components(q, pos)
        if "tri_sum_real" not in state:
            shape = (len(FULL_LAYERS), query_heads, 128)
            state["tri_sum_real"] = torch.zeros(
                shape, dtype=torch.float32, device=q.device
            )
            state["tri_sum_imag"] = torch.zeros_like(state["tri_sum_real"])
            state["tri_sum_abs"] = torch.zeros_like(state["tri_sum_real"])
            state["tri_count"] = np.zeros(len(FULL_LAYERS), dtype=np.int64)
        state["tri_sum_real"][fi].add_(real.sum(0))
        state["tri_sum_imag"][fi].add_(imag.sum(0))
        state["tri_sum_abs"][fi].add_(
            torch.sqrt(real.square() + imag.square()).sum(0)
        )
        state["tri_count"][fi] += count


@torch.no_grad()
def _record_attention(layer, query, kv_cache, metadata, output):
    ctx = _CTX
    if ctx is None:
        return
    fi = FULL_LAYERS.index(layer.indexer.layer_id)
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = _worker_states(ctx["runner"]).get(req_id)
        record = state and state["record"]
        if not record or state["record_finalized"]:
            continue
        begin, end = max(start, record["start"]), min(start + count, record["end"])
        if begin >= end:
            continue
        _, size = parallel.rank_size()
        if not hasattr(layer, "_q38_loo_metric"):
            weight = output_weight(layer.o_proj)
            if size > 1:
                weight = parallel.all_gather(weight, 1)
            layer._q38_loo_metric = head_metrics(weight, NUM_KV_HEADS, layer.head_dim)
        req_index = ctx["req_ids"].index(req_id)
        # KV has already been written by the native owner. Include every cached
        # token in the softmax denominator, masked by its actual selected list.
        slots = torch.arange(start + count, device=query.device)
        block_size = kv_cache.shape[2]
        pages = metadata.block_table[req_index, slots // block_size].long()
        kv = kv_cache[pages, :, slots % block_size, :]
        if size > 1:
            kv = parallel.all_gather(kv, 1)
            if size > NUM_KV_HEADS:
                kv = kv[:, ::size // NUM_KV_HEADS]
        keys, values = kv.split(layer.head_dim, dim=-1)
        if "record_umax" not in state:
            state["record_umax"] = torch.zeros(
                (len(FULL_LAYERS), NUM_KV_HEADS, state["n"]),
                dtype=torch.float32, device=query.device,
            )
            state["record_loo_rows"] = np.zeros(len(FULL_LAYERS), dtype=np.int64)
        # ponytail: bounded row chunks keep Gram-expansion scratch small; tune
        # only if offline recording throughput becomes the bottleneck.
        for first in range(begin, end, 8):
            assert state["record_loo_rows"][fi] == first - record["start"], "duplicate or missing LOO rows"
            last = min(first + 8, end)
            section = slice(offset + first - start, offset + last - start)
            queries = query[section]
            actual = output[section]
            if size > 1:
                queries = parallel.all_gather(queries, 1)
                actual = parallel.all_gather(actual, 1)
            influence, reproduced = sparse_loo(
                queries, keys, values, layer.topk_indices_buffer[section],
                torch.arange(first, last, device=query.device),
                layer._q38_loo_metric, state["n"],
            )
            relative = (reproduced - actual.float()).flatten(1).norm(dim=1) / actual.float().flatten(1).norm(dim=1).clamp_min(1e-8)
            if not torch.isfinite(relative).all() or relative.max() > 0.05:
                raise RuntimeError(f"main-attention LOO reconstruction failed at L{FULL_LAYERS[fi]}: {relative.tolist()}")
            state["record_umax"][fi] = torch.maximum(state["record_umax"][fi], influence.amax(1))
            state["record_loo_rows"][fi] += last - first


@torch.no_grad()
def _main_key_range(runner, req_id, main_info, start, end):
    assert 0 <= start <= end
    _, layer, gid = main_info
    if start == end:
        return layer.kv_cache.new_empty((0, layer.kv_cache.shape[1], layer.kv_cache.shape[-1] // 2))
    req_index = runner.req_states.req_id_to_index[req_id]
    tables = runner.block_tables
    block_size = tables.block_sizes[gid]
    row_count = int(tables.num_blocks.np[gid, req_index])
    assert row_count >= cdiv(end, block_size), (row_count, end, block_size)
    rows = tables.block_tables[gid].gpu[req_index, :row_count].long()
    kv = layer.kv_cache
    head_dim = kv.shape[-1] // 2
    positions = torch.arange(start, end, dtype=torch.long, device=kv.device)
    blocks = rows[positions // block_size]
    offsets = positions % block_size
    return kv[blocks, :, offsets, :head_dim]


@torch.no_grad()
def _main_keys(runner, req_id, state, main_info):
    _, _, gid = main_info
    row_count = int(runner.block_tables.num_blocks.np[
        gid, runner.req_states.req_id_to_index[req_id]
    ])
    assert row_count == cdiv(state["n"], runner.block_tables.block_sizes[gid])
    return _main_key_range(runner, req_id, main_info, 0, state["n"])


@torch.no_grad()
def _probe_kvzip(layer_name, queries, keys):
    ctx = _CTX
    if ctx is None or not ctx["has_kvzip_probe"]:
        return
    match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
    layer = int(match.group(1)) if match else None
    if layer not in FULL_LAYERS:
        return
    expected = sum(count for _, _, _, count in ctx["prefill_segments"])
    if queries.shape[0] != expected or keys.shape[0] != expected:
        return
    fi = FULL_LAYERS.index(layer)
    runner = ctx["runner"]
    main_info = _cache_layers(runner)[fi][0]
    states = _worker_states(runner)
    for offset, req_id, start, count in ctx["prefill_segments"]:
        state = states.get(req_id)
        probe = state.get("probe") if state is not None else None
        if not isinstance(probe, dict):
            continue
        req_index = runner.req_states.req_id_to_index[req_id]
        prompt_len = int(runner.req_states.prefill_len.np[req_index])
        if start < state["n"] or start >= prompt_len:
            continue
        count = min(count, prompt_len - start)
        if count <= 0:
            continue
        query = queries[offset : offset + count].reshape(
            count, parallel.local_heads(NUM_QUERY_HEADS), -1
        )
        new_keys = keys[offset : offset + count].reshape(
            count, parallel.local_heads(NUM_KV_HEADS), -1
        )
        item = probe["kvzip"]
        target_start, target_end, sink = (
            item[name] for name in ("start", "end", "sink")
        )
        sink_keys = _main_key_range(runner, req_id, main_info, 0, sink)
        target_keys = _main_key_range(
            runner, req_id, main_info, target_start, target_end
        )
        own_prev = _main_key_range(
            runner, req_id, main_info, state["n"], start
        )
        torch.cuda.synchronize()
        started = time.perf_counter()
        scores = kvzip_layer_scores(
            query, sink_keys, target_keys, own_prev, new_keys, return_heads=True
        )
        scores = parallel.shared_kv_scores(scores)
        torch.cuda.synchronize()
        session = WORKER_SESSIONS[state["session"]["key"]]
        session["probe_seconds"].setdefault("kvzip", 0.0)
        session["probe_seconds"]["kvzip"] += time.perf_counter() - started
        stored = session["probe_scores"].get("kvzip")
        if stored is None:
            stored = session["probe_scores"]["kvzip"] = torch.zeros(
                (len(FULL_LAYERS), state["n"]),
                dtype=torch.float32,
                device=query.device,
            )
        target = stored[fi, target_start:target_end]
        target.copy_(torch.maximum(target, scores))
        is_last_layer = fi == len(FULL_LAYERS) - 1
        if (
            is_last_layer
            and start + count == prompt_len
            and not state.get("_kvzip_covered")
        ):
            coverage = session.get("kvzip_coverage")
            if coverage is None:
                coverage = session["kvzip_coverage"] = np.zeros(
                    state["n"], dtype=np.uint8
                )
            coverage[target_start:target_end] += 1
            state["_kvzip_covered"] = True


@torch.no_grad()
def _snapkv_scores(runner, req_id, state):
    seen = state.get("snap_seen")
    if seen is None:
        raise RuntimeError(f"request {req_id} has no SnapKV queries")
    missing = np.argwhere(~seen)
    if missing.size:
        raise RuntimeError(f"missing SnapKV queries: {missing[:8].tolist()}")
    window = state["snap_queries"].shape[1]
    output = []
    for fi, (main_info, _, _) in enumerate(_cache_layers(runner)):
        output.append(snapkv_layer_scores(
            state["snap_queries"][fi],
            _main_keys(runner, req_id, state, main_info),
            state["n"] - window,
            return_heads=True,
        ))
        output[-1] = parallel.shared_kv_scores(output[-1], "mean")
    return torch.stack(output).cpu().numpy().astype(np.float32, copy=False)


def _finish_tri_calibration(req_id, state):
    counts = state.get("tri_count")
    if counts is None or np.any(counts != state["n"]):
        raise RuntimeError(f"incomplete TriAttention calibration: {counts}")
    divisor = torch.as_tensor(
        counts[:, None, None],
        dtype=torch.float32,
        device=state["tri_sum_real"].device,
    )
    arrays = [
        (state[name] / divisor).cpu().numpy().astype(np.float32, copy=False)
        for name in ("tri_sum_real", "tri_sum_imag", "tri_sum_abs")
    ]
    TRI_RECORDS[req_id] = dict(
        q_mean_real=arrays[0],
        q_mean_imag=arrays[1],
        q_abs_mean=arrays[2],
        full_layers=np.asarray(FULL_LAYERS, dtype=np.int32),
        num_query_heads=np.asarray(NUM_QUERY_HEADS, dtype=np.int32),
        num_kv_heads=np.asarray(NUM_KV_HEADS, dtype=np.int32),
        meta=np.asarray(json.dumps({
            "rope_theta": 1e7,
            "rotary_dim": 64,
            "head_dim": 256,
            "hook": "post-norm post-RoPE query, analytically unrotated",
            "calib_tokens": int(state["n"]),
        })),
    )


def _tri_stats(device):
    path = os.environ.get("KVC_TRI_STATS")
    if not path or not os.path.isfile(path):
        raise FileNotFoundError(f"KVC_TRI_STATS not found: {path}")
    rank, size = parallel.rank_size()
    lo, hi = parallel.head_range(NUM_QUERY_HEADS, rank, size)
    key = (path, str(device), rank, size)
    if key not in _TRI_STATS:
        with np.load(path) as source:
            assert np.array_equal(source["full_layers"], FULL_LAYERS)
            assert int(source["num_query_heads"]) == NUM_QUERY_HEADS
            assert int(source["num_kv_heads"]) == NUM_KV_HEADS
            arrays = [
                torch.as_tensor(
                    source[name], dtype=torch.float32, device=device
                )
                for name in ("q_mean_real", "q_mean_imag", "q_abs_mean")
            ]
        expected = (len(FULL_LAYERS), NUM_QUERY_HEADS, 128)
        assert all(tuple(array.shape) == expected for array in arrays)
        _TRI_STATS[key] = [array[:, lo:hi] for array in arrays]
    return _TRI_STATS[key]


@torch.no_grad()
def _triattention_scores(runner, req_id, state):
    stats = _tri_stats(runner.device)
    output = []
    for fi, (main_info, _, _) in enumerate(_cache_layers(runner)):
        keys = _main_keys(runner, req_id, state, main_info)
        args = (keys, stats[0][fi], stats[1][fi], stats[2][fi])
        if parallel.rank_size()[1] == 1:
            output.append(triattention_score_keys(*args))
        else:
            output.append(parallel.shared_kv_scores(parallel.tri_head_scores(*args)))
    return torch.stack(output).cpu().numpy().astype(np.float32, copy=False)


@torch.no_grad()
def _keydiff_scores(runner, req_id, state):
    output = []
    for main_info, _, _ in _cache_layers(runner):
        keys = _main_keys(runner, req_id, state, main_info)
        if parallel.rank_size()[1] == 1:
            output.append(keydiff_layer_scores(keys))
        else:
            output.append(parallel.shared_kv_scores(parallel.keydiff_head_scores(keys)))
    return torch.stack(output).cpu().numpy().astype(np.float32, copy=False)


@torch.no_grad()
def _kvzap_scores(req_id, state):
    seen = state.get("kvzap_seen")
    if seen is None:
        raise RuntimeError(f"request {req_id} has no KVzap prefill scores")
    missing = np.argwhere(~seen)
    if missing.size:
        raise RuntimeError(f"missing KVzap prefill scores: {missing[:8].tolist()}")
    if parallel.rank_size()[0] != 0:
        return np.empty((len(FULL_LAYERS), state["n"]), dtype=np.float32)
    return state["kvzap_scores"].cpu().numpy().astype(np.float32, copy=False)


@torch.no_grad()
def _compact_request(runner, req_id, state):
    torch.cuda.synchronize()
    score_started = time.perf_counter()
    if state["tri_dump"] is not None:
        _finish_tri_calibration(req_id, state)
    score_methods = list(state["probe"])
    if (
        state["method"] in ("paper_transfer", "snapkv", "triattention", "keydiff", "kvzap")
        and any(k < state["n"] for k in state["K_layers"])
        and state["method"] not in score_methods
    ):
        score_methods.insert(0, state["method"])
    scores_by_method = {}
    probe_seconds = {}
    for method in score_methods:
        method_started = time.perf_counter()
        if method == "paper_transfer":
            if "feats" not in state:
                raise RuntimeError(f"request {req_id} has no GDN features")
            missing = np.argwhere(~state["seen"])
            if missing.size:
                raise RuntimeError(
                    f"missing GDN features: {missing[:8].tolist()}"
                )
            values = paper_transfer_scores(
                state["feats"], state["n"],
                gather_features=(parallel.gather_gdn_features if parallel.rank_size()[1] > 1 else None),
            )
        elif method == "snapkv":
            values = _snapkv_scores(runner, req_id, state)
        elif method == "triattention":
            values = _triattention_scores(runner, req_id, state)
        elif method == "kvzap":
            values = _kvzap_scores(req_id, state)
        else:
            assert method == "keydiff"
            values = _keydiff_scores(runner, req_id, state)
        scores_by_method[method] = parallel.sync_from_rank0(values, runner.device)
        elapsed = time.perf_counter() - method_started
        if method == "kvzap":
            elapsed += float(state.get("kvzap_seconds", 0.0))
        probe_seconds[method] = elapsed
    scores = scores_by_method.get(state["method"])
    keep, keep_blocks = select_keep(
        scores,
        state["n"],
        state["prot"],
        state["K_layers"],
        state["method"],
    )
    gate_heads = None
    capture_gate = state["gate_dump"] or (
        state["record"] and state["record"]["features"]
    )
    if capture_gate:
        counts = state.get("gate_count")
        if counts is None or np.any(counts != state["n"]):
            raise RuntimeError(f"incomplete output-gate capture: {counts}")
        gate_heads = (
            state["gate_sum"] / torch.as_tensor(
                counts[:, None], dtype=torch.float32, device=state["gate_sum"].device
            )
        ).cpu().numpy()
    score_seconds = time.perf_counter() - score_started

    compact_started = time.perf_counter()
    req_index = runner.req_states.req_id_to_index[req_id]
    tables = runner.block_tables
    main_before = []
    main_after = []
    compressed_before = []
    compressed_after = []
    raw_pages_reset = []
    for fi, (main_info, compressed_info, raw_info) in enumerate(
        _cache_layers(runner)
    ):
        k_layer = state["K_layers"][fi]
        _, layer, gid = main_info
        assert tables.blocks_per_kv_block[gid] == 1
        block_size = tables.block_sizes[gid]
        assert tables.kernel_block_sizes[gid] == block_size
        row_count = int(tables.num_blocks.np[gid, req_index])
        assert row_count == cdiv(state["n"], block_size), (
            fi, row_count, state["n"], block_size
        )
        row_tensor = tables.block_tables[gid].gpu[req_index]
        row = row_tensor[:row_count].cpu().numpy().copy()
        kv = layer.kv_cache
        assert kv.dim() == 4 and tuple(kv.shape[1:]) == (
            parallel.local_heads(NUM_KV_HEADS), block_size, 512
        ), (fi, tuple(kv.shape), block_size)
        gather_rows(kv, row, keep[fi], row, block_size)
        new_count = cdiv(k_layer, block_size)
        row_tensor[new_count:row_count].zero_()
        tables.num_blocks.np[gid, req_index] = new_count
        main_before.append(row_count)
        main_after.append(new_count)

        _, index_layer, index_gid = compressed_info
        assert tables.blocks_per_kv_block[index_gid] == 1
        index_page_tokens = tables.block_sizes[index_gid]
        assert tables.kernel_block_sizes[index_gid] == index_page_tokens
        index_row_count = int(tables.num_blocks.np[index_gid, req_index])
        assert index_row_count == cdiv(state["n"], index_page_tokens)
        index_row_tensor = tables.block_tables[index_gid].gpu[req_index]
        index_row = index_row_tensor[:index_row_count].cpu().numpy().copy()
        index_kv = index_layer.kv_cache
        assert index_kv.dim() == 4 and index_kv.shape[2] == 1, (
            fi, tuple(index_kv.shape)
        )
        states_per_page = index_kv.shape[1]
        assert index_page_tokens == states_per_page * QSA_BLOCK_SIZE, (
            index_page_tokens, states_per_page
        )
        gather_qsa_blocks(index_kv, index_row, keep_blocks[fi], index_row, states_per_page)
        index_new_count = cdiv(k_layer, index_page_tokens)
        index_row_tensor[index_new_count:index_row_count].zero_()
        tables.num_blocks.np[index_gid, req_index] = index_new_count
        compressed_before.append(index_row_count)
        compressed_after.append(index_new_count)

        # The crop boundary is a complete QSA group. Reset the transient ring;
        # subsequent rows rebuild it in the new compacted logical coordinates.
        _, raw_layer, raw_gid = raw_info
        assert tables.blocks_per_kv_block[raw_gid] == 1
        assert int(tables.num_blocks.np[raw_gid, req_index]) == 1
        raw_page = int(tables.block_tables[raw_gid].gpu[req_index, 0].item())
        raw_layer.kv_cache[raw_page].zero_()
        raw_pages_reset.append(raw_page)
    tables.num_blocks.copy_to_uva()
    torch.cuda.synchronize()
    compact_seconds = time.perf_counter() - compact_started

    state["compacted"] = True
    stats = {
        "n": state["n"],
        "p": state["p"],
        "protect_requested": state["protect_requested"],
        "protect_effective": state["prot"],
        "K": state["K"],
        "E": state["E"],
        "qsa_block_size": QSA_BLOCK_SIZE,
        "budget": state["budget"],
        "K_layers": state["K_layers"],
        "E_layers": state["E_layers"],
        "K_blocks_layers": state["K_blocks_layers"],
        "E_blocks_layers": state["E_blocks_layers"],
        "method": state["method"],
        "score_seconds": score_seconds,
        "compact_seconds": compact_seconds,
        "main_pages_before": main_before,
        "main_pages_after": main_after,
        "compressed_pages_before": compressed_before,
        "compressed_pages_after": compressed_after,
        "raw_pages_reset": raw_pages_reset,
    }
    session_cfg = state["session"]
    if session_cfg is not None:
        stats["session"] = dict(session_cfg)
    if session_cfg is not None and session_cfg["op"] == "create":
        session = WORKER_SESSIONS[session_cfg["key"]]
        session["page_ids"] = {
            info[2]: tables.block_tables[info[2]].gpu[
                req_index, :int(tables.num_blocks.np[info[2], req_index])
            ].cpu().tolist()
            for main, compressed, _ in _cache_layers(runner)
            for info in (main, compressed)
        }
        session["main_pages_after"] = list(main_after)
        session["compressed_pages_after"] = list(compressed_after)
        session["probe_scores"] = {
            method: scores_by_method[method] for method in state["probe"]
        }
        session["probe_seconds"] = {
            method: probe_seconds[method] for method in state["probe"]
        }
        stats["probe_seconds"] = dict(session["probe_seconds"])
    _record_stats(req_id, state, stats)
    if state["dump"] and parallel.rank_size()[0] == 0:
        width = max(map(len, keep))
        packed_blocks = np.full(
            (len(keep), width), -1, dtype=np.int32
        )
        for fi, tokens in enumerate(keep):
            packed_blocks[fi, : len(tokens)] = tokens
        np.savez(
            state["dump"],
            **stats,
            keep_tokens=packed_blocks,
            scores=(scores if scores is not None else np.empty((0,), np.float32)),
        )
    if state["gate_dump"]:
        rank, size = parallel.rank_size()
        full_gate_heads = gate_heads
        if size > 1:
            full_gate_heads = parallel.all_gather(
                torch.as_tensor(gate_heads, device=runner.device), 1
            ).cpu().numpy()
        if rank == 0:
            np.savez(
                state["gate_dump"],
                gate_heads=full_gate_heads,
                full_layers=np.asarray(FULL_LAYERS, dtype=np.int32),
                gqa=np.asarray(NUM_QUERY_HEADS // NUM_KV_HEADS, dtype=np.int32),
                tokens=np.asarray(state["n"], dtype=np.int64),
            )
    if state["record"] and state["record"]["features"]:
        state["record_feats"] = state["feats"].cpu().numpy()
        state["record_gate_heads"] = gate_heads
        if state["record"]["gate_tokens"]:
            state["record_gate_tokens"] = state.pop(
                "gate_tokens"
            ).cpu().numpy()
    state.pop("feats", None)
    state.pop("seen", None)
    state.pop("gate_sum", None)
    state.pop("gate_count", None)
    state.pop("gate_tokens", None)
    state.pop("snap_queries", None)
    state.pop("snap_seen", None)
    state.pop("kvzap_scores", None)
    state.pop("kvzap_seen", None)
    state.pop("kvzap_seconds", None)
    state.pop("tri_sum_real", None)
    state.pop("tri_sum_imag", None)
    state.pop("tri_sum_abs", None)
    state.pop("tri_count", None)


@torch.no_grad()
def _finish_record(req_id, state):
    record = state["record"]
    expected = record["end"] - record["start"]
    rows = state.pop("record_loo_rows", None)
    if rows is None or np.any(rows != expected):
        raise RuntimeError(f"incomplete sparse LOO capture for {req_id}: {rows}, expected {expected}")
    umax = state.pop("record_umax").cpu().numpy()
    assert np.isfinite(umax).all()
    RECORDS[req_id] = {
        "n": state["n"], "qsa_block_size": QSA_BLOCK_SIZE,
        "u_max_kv": umax, "loo_rows": rows.copy(),
        "feats": state.pop("record_feats", None),
        "gate_heads": state.pop("record_gate_heads", None),
        "gate_tokens": state.pop("record_gate_tokens", None),
    }
    state["record_finalized"] = True


def patch_worker():
    original_initialize = GPUModelRunner.initialize_kv_cache
    original_add = GPUModelRunner.add_requests
    original_finish = GPUModelRunner.finish_requests
    original_prepare = GPUModelRunner.prepare_inputs
    original_execute = GPUModelRunner.execute_model
    original_slots = BlockTables.compute_slot_mappings
    original_flash_build = FlashAttentionMetadataBuilder.build
    original_qsa_build = QSAMetadataBuilder.build
    original_core = QwenGatedDeltaNetAttention._forward_core
    original_fused = gdn_module.fused_post_conv_prep
    original_attn_forward = Qwen3NextAttention.forward
    qsa_attn_cls = getattr(qsa_module, "Qwen4ExpQSAAttention", None)
    original_qsa_attn_forward = (
        qsa_attn_cls.forward if qsa_attn_cls is not None else None
    )
    original_project = Qwen3NextAttention._project_qkv_gate
    original_attention = Qwen4ExpQSAFlashAttentionImpl.forward_qsa

    def initialize(self, kv_cache_config, *args, **kwargs):
        global _RUNNER
        result = original_initialize(self, kv_cache_config, *args, **kwargs)
        max_reqs = self.max_num_reqs
        max_tokens = self.max_num_tokens
        self._q38_kvc_seq_lens = torch.empty(
            (len(FULL_LAYERS), max_reqs),
            dtype=self.input_buffers.seq_lens.dtype,
            device=self.device,
        )
        self._q38_kvc_e_req = torch.zeros(
            (len(FULL_LAYERS), max_reqs),
            dtype=torch.int32,
            device=self.device,
        )
        self._q38_kvc_e_tok = torch.zeros(
            (len(FULL_LAYERS), max_tokens),
            dtype=torch.int64,
            device=self.device,
        )
        flash_builder_layers = {}
        qsa_builder_layers = {}
        compact_gids = {}
        for gid, group in enumerate(self.kv_cache_config.kv_cache_groups):
            assert len(group.layer_names) == 1, group.layer_names
            name = group.layer_names[0]
            match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
            layer = int(match.group(1)) if match else None
            if layer not in FULL_LAYERS:
                continue
            fi = FULL_LAYERS.index(layer)
            if name.endswith(".self_attn.attn"):
                kind = "main"
            elif name.endswith(".self_attn.indexer.compressed_key_cache"):
                kind = "compressed"
            elif name.endswith(".self_attn.indexer.raw_key_cache"):
                kind = "raw"
            else:
                continue
            if kind != "raw":
                assert self.block_tables.blocks_per_kv_block[gid] == 1
                compact_gids[gid] = fi
            for attn_group in self.attn_groups[gid]:
                builder = attn_group.get_metadata_builder(0)
                if kind == "main":
                    assert isinstance(builder, FlashAttentionMetadataBuilder), (
                        layer, type(builder)
                    )
                    flash_builder_layers[builder] = fi
                else:
                    assert isinstance(builder, QSAMetadataBuilder), (
                        layer, type(builder)
                    )
                    qsa_builder_layers[builder] = fi
        expected = list(range(len(FULL_LAYERS))) * 2
        assert sorted(compact_gids.values()) == sorted(expected)
        assert sorted(flash_builder_layers.values()) == list(
            range(len(FULL_LAYERS))
        )
        assert sorted(qsa_builder_layers.values()) == sorted(expected)
        self._q38_kvc_flash_builder_layers = flash_builder_layers
        self._q38_kvc_qsa_builder_layers = qsa_builder_layers
        self._q38_kvc_compact_gids = compact_gids
        _RUNNER = self
        recurrent = _recurrent_layers(self)
        gdn_count = sum(len(layer.kv_cache) == 2 for _, layer, _ in recurrent)
        ple_count = sum(len(layer.kv_cache) == 1 for _, layer, _ in recurrent)
        print(
            "QWEN38NEXT_KVC_READY runner=v2 "
            f"main={len(flash_builder_layers)} "
            f"index={len(qsa_builder_layers)} gdn={gdn_count} ple={ple_count}",
            flush=True,
        )
        return result

    def add_requests(self, scheduler_output):
        states = _worker_states(self)
        for request in scheduler_output.scheduled_new_reqs:
            prompt_tokens = len(request.prefill_token_ids or ())
            state = parse_kvc(request.sampling_params, prompt_tokens, sessions=WORKER_SESSIONS)
            if state is None:
                states.pop(request.req_id, None)
            else:
                check_engine_config(self.vllm_config)
                states[request.req_id] = state
                session_cfg = state["session"]
                if session_cfg is not None and session_cfg["op"] == "create":
                    key = session_cfg["key"]
                    assert key not in WORKER_SESSIONS, key
                    WORKER_SESSIONS[key] = {
                        **{name: state[name] for name in (
                            "n", "p", "prot", "protect_requested", "budget",
                            "gate_path", "method", "K_layers", "E_layers",
                        )},
                        "request_id": request.req_id,
                        "page_ids": {gid: list(ids) for gid, ids in enumerate(request.block_ids)},
                        "recurrent": {}, "probe_scores": {}, "probe_seconds": {},
                        "kvzip_coverage": None,
                    }
        return original_add(self, scheduler_output)

    def finish_requests(self, scheduler_output):
        finished = set(scheduler_output.finished_req_ids or ())
        finished.update(scheduler_output.preempted_req_ids or ())
        result = original_finish(self, scheduler_output)
        states = _worker_states(self)
        for req_id in finished:
            state = states.pop(req_id, None)
            if state is not None and not state["compacted"] and state["session"]:
                WORKER_SESSIONS.pop(state["session"]["key"], None)
        return result

    def prepare(self, scheduler_output, batch_req_state, batch_desc):
        global _CTX
        _CTX = None
        result = original_prepare(
            self, scheduler_output, batch_req_state, batch_desc
        )
        num_reqs = result.num_reqs
        req_ids = result.req_ids
        states = _worker_states(self)
        if not any(states.get(req_id) is not None for req_id in req_ids):
            return result

        scheduled = np.asarray(result.num_scheduled_tokens, dtype=np.int64)
        computed = result.num_computed_tokens_np.astype(np.int64, copy=True)
        e_layers = np.zeros((len(FULL_LAYERS), num_reqs), dtype=np.int32)
        boundaries = []
        segments = []
        offset = 0
        has_paper_prefill = False
        for index, req_id in enumerate(req_ids):
            state = states.get(req_id)
            if state is not None:
                session_cfg = state["session"]
                if (
                    session_cfg is not None
                    and session_cfg["op"] == "reuse"
                    and not state["recurrent_restored"]
                ):
                    assert computed[index] == state["n"], (
                        req_id, computed[index], state["n"]
                    )
                    _restore_recurrent(self, req_id, state)
                    state["recurrent_restored"] = True
                    session = WORKER_SESSIONS[session_cfg["key"]]
                    stats = {
                        "session": dict(session_cfg),
                        "n": state["n"],
                        "p": state["p"],
                        "protect_requested": state["protect_requested"],
                        "protect_effective": state["prot"],
                        "budget": state["budget"],
                        "method": state["method"],
                        "K": state["K"],
                        "E": state["E"],
                        "K_layers": list(state["K_layers"]),
                        "E_layers": list(state["E_layers"]),
                        "query_tokens": int(
                            self.req_states.prefill_len.np[
                                self.req_states.req_id_to_index[req_id]
                            ]
                        ) - state["n"],
                        "first_step_scheduled_tokens": int(scheduled[index]),
                        "main_pages_after": list(session["main_pages_after"]),
                        "compressed_pages_after": list(
                            session["compressed_pages_after"]
                        ),

                    }
                    _record_stats(req_id, state, stats)
                if state["compacted"]:
                    e_layers[:, index] = state["E_layers"]
                elif computed[index] + scheduled[index] == state["n"]:
                    boundaries.append(req_id)
            if scheduled[index] > 0:
                segments.append((
                    offset, req_id, int(computed[index]), int(scheduled[index])
                ))
                if (
                    state is not None
                    and (
                        _scores_requested(state, "paper_transfer")
                        or (
                            state["record"]
                            and state["record"]["features"]
                        )
                    )
                    and computed[index] < state["n"]
                ):
                    has_paper_prefill = True
                offset += int(scheduled[index])

        e_cpu = torch.as_tensor(e_layers, dtype=torch.int32)
        self._q38_kvc_e_req[:, :num_reqs].copy_(e_cpu, non_blocking=True)
        has_compacted = bool(e_layers.any())
        if has_compacted:
            total = int(scheduled.sum())
            repeated = np.repeat(e_layers.astype(np.int64), scheduled, axis=1)
            self._q38_kvc_e_tok[:, :total].copy_(
                torch.as_tensor(repeated, dtype=torch.int64), non_blocking=True
            )
        logical = computed + scheduled
        _CTX = {
            "runner": self,
            "req_ids": req_ids,
            "num_reqs": num_reqs,
            "e_req_cpu": e_cpu,
            "e_req_gpu": self._q38_kvc_e_req[:, :num_reqs],
            "e_tok": self._q38_kvc_e_tok,
            "has_compacted": has_compacted,
            "boundaries": boundaries,
            "prefill_segments": segments,
            "has_paper_prefill": has_paper_prefill,
            "has_gate_capture": any(
                states.get(req_id) is not None
                and (
                    states[req_id]["gate_dump"] is not None
                    or (
                        states[req_id]["record"]
                        and states[req_id]["record"]["features"]
                    )
                )
                and computed[index] < states[req_id]["n"]
                for index, req_id in enumerate(req_ids)
            ),
            "has_snapkv_prefill": any(
                states.get(req_id) is not None
                and _scores_requested(states[req_id], "snapkv")
                and computed[index] < states[req_id]["n"]
                for index, req_id in enumerate(req_ids)
            ),
            "has_kvzap_prefill": any(
                states.get(req_id) is not None
                and _scores_requested(states[req_id], "kvzap")
                and computed[index] < states[req_id]["n"]
                for index, req_id in enumerate(req_ids)
            ),
            "has_tri_calibration": any(
                states.get(req_id) is not None
                and states[req_id]["tri_dump"] is not None
                and computed[index] < states[req_id]["n"]
                for index, req_id in enumerate(req_ids)
            ),
            "has_kvzip_probe": any(
                states.get(req_id) is not None
                and isinstance(states[req_id].get("probe"), dict)
                for req_id in req_ids
            ),
            "reduced_seq_lens": [
                (logical - e_layers[fi]).astype(np.int64).tolist()
                for fi in range(len(FULL_LAYERS))
            ],
        }
        return result

    def slot_mappings(
        self,
        idx_mapping,
        query_start_loc,
        positions,
        num_tokens_padded,
        out=None,
    ):
        result = original_slots(
            self,
            idx_mapping,
            query_start_loc,
            positions,
            num_tokens_padded,
            out,
        )
        ctx = _CTX
        if ctx is None or not ctx["has_compacted"]:
            return result
        slots = self.slot_mappings if out is None else out
        num_reqs = idx_mapping.shape[0]
        compact_gids = ctx["runner"]._q38_kvc_compact_gids
        for gid, fi in compact_gids.items():
            mapped_positions = positions - ctx["e_tok"][
                fi, : positions.shape[0]
            ]
            block_table_module._compute_slot_mappings_kernel[
                (1, num_reqs + 1)
            ](
                slots.shape[1],
                idx_mapping,
                query_start_loc,
                mapped_positions,
                self.block_table_ptrs[gid : gid + 1],
                self.block_table_strides[gid : gid + 1],
                self.block_sizes_tensor[gid : gid + 1],
                self.kernel_block_sizes_tensor[gid : gid + 1],
                self.slot_mapping_enabled[gid : gid + 1],
                slots[gid : gid + 1],
                slots.stride(0),
                self.cp_rank,
                CP_SIZE=self.cp_size,
                CP_INTERLEAVE=self.cp_interleave,
                PAD_ID=PAD_SLOT_ID,
                TRITON_BLOCK_SIZE=1024,
            )
        return result

    def adjusted_metadata(builder, common_attn_metadata, mapping):
        ctx = _CTX
        if ctx is not None and ctx["has_compacted"]:
            fi = mapping(ctx["runner"]).get(builder)
            if fi is not None:
                runner = ctx["runner"]
                seq_lens = common_attn_metadata.seq_lens
                buffer = runner._q38_kvc_seq_lens[fi, : seq_lens.shape[0]]
                buffer.copy_(seq_lens)
                buffer[: ctx["num_reqs"]].sub_(ctx["e_req_gpu"][fi])
                seq_lens_cpu = common_attn_metadata._seq_lens_cpu
                if seq_lens_cpu is not None:
                    seq_lens_cpu = seq_lens_cpu.clone()
                    seq_lens_cpu[: ctx["num_reqs"]].sub_(ctx["e_req_cpu"][fi])
                upper = common_attn_metadata.seq_lens_cpu_upper_bound
                if upper is not None:
                    upper = upper.clone()
                    upper[: ctx["num_reqs"]].sub_(ctx["e_req_cpu"][fi])
                return common_attn_metadata.replace(
                    seq_lens=buffer,
                    _seq_lens_cpu=seq_lens_cpu,
                    seq_lens_cpu_upper_bound=upper,
                    max_seq_len=max(ctx["reduced_seq_lens"][fi]),
                    _num_computed_tokens_cache=None,
                )
        return common_attn_metadata

    def flash_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common_attn_metadata = adjusted_metadata(
            self,
            common_attn_metadata,
            lambda runner: runner._q38_kvc_flash_builder_layers,
        )
        return original_flash_build(
            self, common_prefix_len, common_attn_metadata, fast_build=fast_build
        )

    def qsa_build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        common_attn_metadata = adjusted_metadata(
            self,
            common_attn_metadata,
            lambda runner: runner._q38_kvc_qsa_builder_layers,
        )
        return original_qsa_build(
            self, common_prefix_len, common_attn_metadata, fast_build=fast_build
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
            _stash_features(_CURRENT_GDN_LAYER, result[2], result[3], result[4])
        return result

    def _extract_hidden_states(args, kwargs):
        hidden_states = kwargs.get("hidden_states") if kwargs else None
        if hidden_states is None:
            tensors = [a for a in args if torch.is_tensor(a) and a.is_floating_point()]
            if tensors:
                hidden_states = tensors[0]
        return hidden_states

    def attn_forward(self, *args, **kwargs):
        hidden_states = _extract_hidden_states(args, kwargs)
        if hidden_states is not None:
            _stash_kvzap_scores(getattr(self, "layer_name", ""), hidden_states)
        return original_attn_forward(self, *args, **kwargs)

    def qsa_attn_forward(self, *args, **kwargs):
        hidden_states = _extract_hidden_states(args, kwargs)
        if hidden_states is not None:
            _stash_kvzap_scores(getattr(self, "layer_name", ""), hidden_states)
        return original_qsa_attn_forward(self, *args, **kwargs)

    def project(self, *args, **kwargs):
        result = original_project(self, *args, **kwargs)
        layer_name = getattr(self, "layer_name", "")
        _stash_snapkv_queries(layer_name, result[0])
        _probe_kvzip(layer_name, result[0], result[1])
        positions = args[1] if len(args) > 1 else kwargs["positions"]
        _stash_tri_calibration(
            getattr(self, "layer_name", ""), result[0], positions
        )
        if result[3] is not None:
            _stash_gate(getattr(self, "layer_name", ""), result[3])
        return result

    def attention(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs):
        result = original_attention(self, layer, query, key, value, kv_cache, attn_metadata, output, *args, **kwargs)
        _record_attention(layer, query, kv_cache, attn_metadata, output)
        return result

    def execute_model(self, *args, **kwargs):
        global _CTX
        _CTX = None
        try:
            result = original_execute(self, *args, **kwargs)
            ctx = _CTX
            if ctx is not None:
                for req_id in ctx["boundaries"]:
                    state = _worker_states(self)[req_id]
                    _compact_request(self, req_id, state)
                    _snapshot_recurrent(self, req_id, state)
                for _, req_id, start, count in ctx["prefill_segments"]:
                    state = _worker_states(self).get(req_id)
                    if (
                        state is not None
                        and state["record"]
                        and not state["record_finalized"]
                        and start + count >= state["record"]["end"]
                    ):
                        _finish_record(req_id, state)
            return result
        finally:
            _CTX = None

    GPUModelRunner.initialize_kv_cache = initialize
    GPUModelRunner.add_requests = add_requests
    GPUModelRunner.finish_requests = finish_requests
    GPUModelRunner.prepare_inputs = prepare
    GPUModelRunner.execute_model = execute_model
    BlockTables.compute_slot_mappings = slot_mappings
    FlashAttentionMetadataBuilder.build = flash_build
    QSAMetadataBuilder.build = qsa_build
    QwenGatedDeltaNetAttention._forward_core = core
    gdn_module.fused_post_conv_prep = fused
    Qwen3NextAttention.forward = attn_forward
    if qsa_attn_cls is not None and qsa_attn_cls is not Qwen3NextAttention:
        qsa_attn_cls.forward = qsa_attn_forward
    Qwen3NextAttention._project_qkv_gate = project
    Qwen4ExpQSAFlashAttentionImpl.forward_qsa = attention
