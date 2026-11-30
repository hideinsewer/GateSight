"""Picklable worker RPCs and CPU assembly of rank-local recording arrays."""

import re

import numpy as np
import torch

from . import RECORDS, STATS
from .parallel import head_range, query_metadata, record_metadata
from .scorer import FULL_LAYERS, LINEAR_LAYERS, NUM_GDN_HEADS, NUM_QUERY_HEADS
from .sessions import WORKER_SESSIONS, fork_session_worker

TRI_RECORDS = {}


def _pop_request(rows, request_id):
    if request_id in rows:
        return rows.pop(request_id)
    # vLLM input_processor.assign_request_id appends 8 hex characters; output
    # processing restores the external ID. Never guess among multiple requests.
    matches = [key for key in rows if re.fullmatch(re.escape(request_id) + r"-[0-9a-fA-F]{8}", key)]
    assert len(matches) <= 1, f"ambiguous qwen38next request ID {request_id!r}: {matches}"
    return rows.pop(matches[0]) if matches else None


def pop_stats(worker, request_id):
    return _pop_request(STATS, request_id)


def probe_seconds(worker, session_key, method):
    session = WORKER_SESSIONS.get(session_key)
    return session["probe_seconds"].get(method) if session is not None else None


def release_session_worker(worker, key):
    # Recurrent tensors are immutable/shared by forks; dropping the final
    # reference frees them. Do not clear a snapshot dict shared with a child.
    return WORKER_SESSIONS.pop(key, None) is not None


def fork_scores(worker, session_key, include_kvzip):
    session = WORKER_SESSIONS.get(session_key)
    if session is None:
        return None
    if isinstance(include_kvzip, (list, tuple, set)):
        wanted = tuple(include_kvzip)
    elif include_kvzip:
        wanted = ("kvzip",)
    else:
        wanted = ()
    global_scores = {}
    for name in wanted:
        arr = session["probe_scores"].get(name)
        if torch.is_tensor(arr):
            arr = arr.float().cpu().numpy()
        global_scores[name] = arr
    scores = global_scores.get("kvzip") if "kvzip" in wanted else None
    coverage = session.get("kvzip_coverage")
    return {
        "ready": bool(session["recurrent"]),
        "methods": list(session["probe_scores"]),
        "kvzip_covered": coverage is not None and bool(np.all(coverage == 1)),
        "kvzip_scores": scores,
        "global_scores": global_scores,
    }


def pop_record(worker, request_id):
    record = _pop_request(RECORDS, request_id)
    return None if record is None else {**record, **record_metadata(record["feats"])}


def dump_tri_stats(worker, request_id):
    stats = _pop_request(TRI_RECORDS, request_id)
    return None if stats is None else {**stats, **query_metadata()}


def _ordered(replies):
    assert replies and all(reply is not None for reply in replies), "missing worker reply"
    replies = sorted(replies, key=lambda reply: reply["rank"])
    size = len(replies)
    assert [reply["rank"] for reply in replies] == list(range(size))
    assert all(reply["size"] == size for reply in replies)
    for reply in replies:
        assert tuple(reply["query_head_range"]) == head_range(NUM_QUERY_HEADS, reply["rank"], size)
    return replies


def _concat(replies, name, axis, shape, range_name, replicated=False):
    arrays = [reply[name] for reply in replies]
    if arrays[0] is None:
        assert all(array is None for array in arrays), name
        return None
    for reply, array in zip(replies, arrays):
        lo, hi = reply[range_name]
        local_shape = list(shape)
        local_shape[axis] = hi - lo
        assert array is not None and array.shape == tuple(local_shape), name
        assert array.dtype == arrays[0].dtype, name
    return arrays[0] if replicated or len(arrays) == 1 else np.concatenate(arrays, axis=axis)


def assemble_record(replies):
    """Assemble GDN/gates; LOO already includes every query head before its norm."""
    replies = _ordered(replies)
    first = replies[0]
    n = first["n"]
    assert first["qsa_block_size"] == 4 and n % 4 == 0
    for reply in replies:
        assert reply["n"] == n and reply["qsa_block_size"] == 4
        assert np.array_equal(reply["loo_rows"], first["loo_rows"]), "LOO row mismatch"
        assert reply["loo_rows"].shape == (len(FULL_LAYERS),)
        assert reply["u_max_kv"].shape == (len(FULL_LAYERS), 2, n)
        assert np.isfinite(reply["u_max_kv"]).all()
        assert reply["gdn_replicated"] == first["gdn_replicated"]
        expected = (0, NUM_GDN_HEADS) if first["gdn_replicated"] else head_range(
            NUM_GDN_HEADS, reply["rank"], len(replies)
        )
        assert tuple(reply["gdn_head_range"]) == expected
    feats = _concat(replies, "feats", 2, (len(LINEAR_LAYERS), n, NUM_GDN_HEADS, 3), "gdn_head_range", replicated=first["gdn_replicated"])
    if feats is not None:
        assert feats.dtype == np.float16
    return {
        **{name: first[name] for name in ("n", "qsa_block_size", "u_max_kv", "loo_rows")},
        "feats": feats,
        "gate_heads": _concat(replies, "gate_heads", 1, (len(FULL_LAYERS), NUM_QUERY_HEADS), "query_head_range"),
        "gate_tokens": _concat(replies, "gate_tokens", 2, (len(FULL_LAYERS), n, NUM_QUERY_HEADS), "query_head_range"),
    }


def assemble_tri_stats(replies):
    replies = _ordered(replies)
    names = ("q_mean_real", "q_mean_imag", "q_abs_mean")
    first = replies[0]
    result = {}
    for name in ("full_layers", "num_query_heads", "num_kv_heads", "meta"):
        assert all(np.array_equal(reply[name], first[name]) for reply in replies), name
        result[name] = first[name]
    for name in names:
        result[name] = _concat(replies, name, 1, (len(FULL_LAYERS), NUM_QUERY_HEADS, 128), "query_head_range")
        assert result[name] is not None and result[name].dtype == np.float32
    return result
