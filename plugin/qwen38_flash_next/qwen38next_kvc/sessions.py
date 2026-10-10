"""Engine page ownership and worker copies communicate only via integer page IDs."""

import re
import time

import numpy as np
import torch

from . import SESSIONS
from .scorer import FULL_LAYERS, LINEAR_LAYERS, QSA_BLOCK_SIZE, budget_layers, kvzip_global_budget, select_keep

WORKER_SESSIONS = {}
_FULL_INDEX = {layer: i for i, layer in enumerate(FULL_LAYERS)}


def _group_info(manager):
    info = getattr(manager, "_q38_kvc_group_info", None)
    if info is not None:
        return info
    info = []
    for group in manager.kv_cache_config.kv_cache_groups:
        assert len(group.layer_names) == 1, group.layer_names
        name = group.layer_names[0]
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        layer = int(match.group(1)) if match else None
        kind = "other"
        if layer in _FULL_INDEX and name.endswith(".self_attn.attn"):
            kind = "main"
        elif layer in _FULL_INDEX and name.endswith(
            ".self_attn.indexer.compressed_key_cache"
        ):
            kind = "compressed"
        elif layer in _FULL_INDEX and name.endswith(
            ".self_attn.indexer.raw_key_cache"
        ):
            kind = "raw"
        info.append((layer, kind))
    manager._q38_kvc_group_info = info
    assert sum(kind == "main" for _, kind in info) == len(FULL_LAYERS), info
    assert sum(kind == "compressed" for _, kind in info) == len(FULL_LAYERS), info
    assert sum(kind == "raw" for _, kind in info) == len(FULL_LAYERS), info
    return info


def _cache_layers(runner):
    cached = getattr(runner, "_q38_kvc_cache_layers", None)
    if cached is not None:
        return cached
    groups = runner.kv_cache_config.kv_cache_groups
    name_to_gid = {
        name: gid for gid, group in enumerate(groups) for name in group.layer_names
    }
    main = {}
    compressed = {}
    raw = {}
    for name, layer in runner.compilation_config.static_forward_context.items():
        match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", name)
        if match is None:
            continue
        layer_index = int(match.group(1))
        if (
            layer_index in FULL_LAYERS
            and name.endswith(".self_attn.attn")
            and hasattr(layer, "kv_cache")
        ):
            main[layer_index] = (name, layer, name_to_gid[name])
        elif (
            layer_index in FULL_LAYERS
            and name.endswith(".self_attn.indexer.compressed_key_cache")
            and hasattr(layer, "kv_cache")
        ):
            compressed[layer_index] = (name, layer, name_to_gid[name])
        elif (
            layer_index in FULL_LAYERS
            and name.endswith(".self_attn.indexer.raw_key_cache")
            and hasattr(layer, "kv_cache")
        ):
            raw[layer_index] = (name, layer, name_to_gid[name])
    assert sorted(main) == FULL_LAYERS, sorted(main)
    assert sorted(compressed) == FULL_LAYERS, sorted(compressed)
    assert sorted(raw) == FULL_LAYERS, sorted(raw)
    cached = [
        (main[layer], compressed[layer], raw[layer]) for layer in FULL_LAYERS
    ]
    runner._q38_kvc_cache_layers = cached
    return cached


@torch.no_grad()
def gather_rows(kv, row_src, keep, row_dst, block_size):
    row_src = np.asarray(row_src)
    row_dst = np.asarray(row_dst)
    kept = np.asarray(keep, dtype=np.int64)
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
    for head in range(kv.shape[1]):
        values = kv[src_blocks, head, src_offsets, :]
        kv[dst_blocks, head, dst_offsets, :] = values


@torch.no_grad()
def gather_qsa_blocks(kv, row_src, keep_blocks, row_dst, states_per_page):
    row_src = np.asarray(row_src)
    row_dst = np.asarray(row_dst)
    kept = np.asarray(keep_blocks, dtype=np.int64)
    destinations = np.arange(len(kept), dtype=np.int64)
    src_pages = torch.as_tensor(
        row_src[kept // states_per_page], device=kv.device, dtype=torch.long
    )
    src_offsets = torch.as_tensor(
        kept % states_per_page, device=kv.device, dtype=torch.long
    )
    dst_pages = torch.as_tensor(
        row_dst[destinations // states_per_page],
        device=kv.device,
        dtype=torch.long,
    )
    dst_offsets = torch.as_tensor(
        destinations % states_per_page, device=kv.device, dtype=torch.long
    )
    assert kv.dim() == 4 and kv.shape[2] == 1
    values = kv[src_pages, src_offsets, 0, :]
    kv[dst_pages, dst_offsets, 0, :] = values


@torch.no_grad()
def regroup_qsa(indexer, raw_keys, positions, keep, row_dst):
    """Rebuild summaries in the compacted main-KV order, with original RoPE positions."""
    from vllm.models.qwen4_exp.nvidia.indexer_qsa import apply_qsa_rope

    kv = indexer.compressed_key_cache.kv_cache
    kept = torch.as_tensor(keep, dtype=torch.long, device=raw_keys.device)
    assert len(kept) % QSA_BLOCK_SIZE == 0
    assert torch.all(kept[1:] > kept[:-1])
    groups = raw_keys.index_select(0, kept).to(kv.device).reshape(-1, QSA_BLOCK_SIZE, raw_keys.shape[-1])
    pooled = groups.float().mean(1).to(groups.dtype)
    first_positions = positions.index_select(-1, kept[::QSA_BLOCK_SIZE]).to(kv.device)
    keys = indexer.k_layernorm(pooled).unsqueeze(1)
    keys = apply_qsa_rope(indexer.rotary_emb, first_positions, keys)
    slots = torch.arange(len(keys), device=kv.device)
    pages = torch.as_tensor(row_dst, dtype=torch.long, device=kv.device)
    kv[pages[slots // kv.shape[1]], slots % kv.shape[1], 0] = keys[:, 0]


def _page_count(tokens, block_size):
    return (tokens + block_size - 1) // block_size


def fork_session(llm, manager, parent_key, forks):
    """Allocate all child pages in the engine, then copy them on every worker."""
    from .rpc import fork_scores, release_session_worker

    assert isinstance(forks, list) and forks, f"invalid forks: {forks!r}"
    parent = SESSIONS.get(parent_key)
    if parent is None:
        raise KeyError(f"unknown qwen38next session {parent_key!r}")
    assert parent["in_flight"] is None, f"session {parent_key!r} is in flight"
    assert parent["ready"] and parent["blocks"], f"session {parent_key!r} is not ready"
    assert all(value == 0 for value in parent["E_layers"]), (
        "fork_session requires an unpruned p=1 parent"
    )
    assert manager is not None, "qwen38next session manager is unavailable"
    keys = [fork.get("key") for fork in forks]
    assert all(isinstance(key, str) and key for key in keys)
    assert len(set(keys)) == len(keys)
    assert all(key not in SESSIONS for key in keys)
    need_scores = any(fork.get("budget") == "kvzip_global" for fork in forks)
    replies = llm.collective_rpc(fork_scores, args=(parent_key, need_scores))
    assert replies and all(reply is not None and reply["ready"] for reply in replies)
    prepared = []
    for fork in forks:
        method = fork["method"]
        assert method in ("paper_transfer", "snapkv", "triattention", "keydiff", "kvzip")
        if any(method not in reply["methods"] for reply in replies):
            raise KeyError(f"missing qwen38next probe scores {method!r}")
        if method == "kvzip":
            assert all(reply["kvzip_covered"] for reply in replies), (
                "incomplete qwen38next kvzip coverage"
            )
        p = float(fork["p"])
        assert 0 < p <= 1
        budget = fork.get("budget", "flat")
        if method == "keydiff":
            assert budget == "flat"
        gate_path = fork.get("gate_path")
        if budget == "kvzip_global":
            assert method == "kvzip"
            scores = replies[0]["kvzip_scores"]
            assert all(np.array_equal(scores, reply["kvzip_scores"]) for reply in replies)
            k_layers, e_layers = kvzip_global_budget(scores, parent["n"], parent["prot"], p)
        else:
            k_layers, e_layers = budget_layers(parent["n"], parent["prot"], p, budget, gate_path)
        prepared.append(dict(
            key=fork["key"], p=p, budget=budget, gate_path=gate_path,
            method=method, k_layers=k_layers, e_layers=e_layers, page_ids={},
        ))

    pool = manager.block_pool
    allocated = []
    copying = False
    try:
        info = _group_info(manager)
        for fork in prepared:
            blocks = {}
            # Retain precisely the main/compressed groups. Recurrent snapshots
            # stay on the workers; reuse allocates their transient slots as before.
            for gid, (layer, kind) in enumerate(info):
                if kind not in ("main", "compressed"):
                    continue
                size = manager.coordinator.single_type_managers[gid].block_size
                assert len(parent["blocks"][gid]) == _page_count(parent["n"], size)
                need = _page_count(fork["k_layers"][_FULL_INDEX[layer]], size)
                if pool.get_num_free_blocks() < need:
                    raise RuntimeError(
                        f"fork {fork['key']!r} {kind} L{layer}: need {need}, "
                        f"free {pool.get_num_free_blocks()}"
                    )
                blocks[gid] = pool.get_new_blocks(need)
                allocated.extend(blocks[gid])
                fork["page_ids"][gid] = [block.block_id for block in blocks[gid]]
            SESSIONS[fork["key"]] = {
                **{name: parent[name] for name in ("n", "prot", "protect_requested", "ctx_hash")},
                **{name: fork[name] for name in ("p", "budget", "gate_path", "method")},
                "K_layers": list(fork["k_layers"]),
                "E_layers": list(fork["e_layers"]),
                "blocks": blocks, "ready": True, "in_flight": None, "parent": parent_key,
            }
        copying = True
        replies = llm.collective_rpc(fork_session_worker, args=(parent_key, prepared))
        assert replies
        errors = [reply["error"] for reply in replies if reply["error"] is not None]
        if errors:
            raise RuntimeError(f"qwen38next fork failed: {errors}")
        output = replies[0]["forks"]
        for fork in prepared:
            key = fork["key"]
            for field in ("K_layers", "E_layers", "main_pages_after", "compressed_pages_after"):
                assert all(reply["forks"][key][field] == output[key][field] for reply in replies), (key, field)
            for field in ("main_pages_after", "compressed_pages_after"):
                SESSIONS[key][field] = output[key][field]
        return output
    except BaseException as error:
        try:
            if copying:
                for key in keys:
                    try:
                        llm.collective_rpc(release_session_worker, args=(key,))
                    except Exception as cleanup_error:
                        error.add_note(f"worker cleanup for {key!r} failed: {cleanup_error}")
        finally:
            for key in keys:
                SESSIONS.pop(key, None)
            pool.free_blocks(reversed(allocated))
        raise


@torch.no_grad()
def fork_session_worker(worker, parent_key, forks):
    """Copy rank-local KV into engine-owned page IDs; never allocate pages."""
    runner = worker.model_runner
    created = []
    output = {}
    try:
        parent = WORKER_SESSIONS[parent_key]
        assert parent["recurrent"]
        for fork in forks:
            key = fork["key"]
            assert key not in WORKER_SESSIONS
            k_layers, e_layers = fork["k_layers"], fork["e_layers"]
            assert e_layers == [parent["n"] - k for k in k_layers]
            scores = parent["probe_scores"][fork["method"]]
            if torch.is_tensor(scores):
                scores = scores.float().cpu().numpy()
            keep, keep_blocks = select_keep(scores, parent["n"], parent["prot"], k_layers, fork["method"])
            started = time.perf_counter()
            main_pages, compressed_pages = [], []
            for fi, (main, compressed, _) in enumerate(_cache_layers(runner)):
                for (_, layer, gid), kind in ((main, "main"), (compressed, "compressed")):
                    size = runner.block_tables.block_sizes[gid]
                    source = parent["page_ids"][gid]
                    destination = fork["page_ids"][gid]
                    assert len(source) == _page_count(parent["n"], size)
                    assert len(destination) == _page_count(k_layers[fi], size)
                    assert set(source).isdisjoint(destination)
                    if kind == "main":
                        gather_rows(layer.kv_cache, source, keep[fi], destination, size)
                        main_pages.append(len(destination))
                    else:
                        states_per_page = layer.kv_cache.shape[1]
                        assert size == states_per_page * QSA_BLOCK_SIZE
                        if keep_blocks[fi] is None:
                            regroup_qsa(main[1].indexer, parent["index_keys"][fi], parent["index_positions"], keep[fi], destination)
                        else:
                            gather_qsa_blocks(layer.kv_cache, source, keep_blocks[fi], destination, states_per_page)
                        compressed_pages.append(len(destination))
            if runner.device.type == "cuda":
                torch.cuda.synchronize(runner.device)
            WORKER_SESSIONS[key] = {
                **{name: parent[name] for name in ("n", "prot", "protect_requested")},
                **{name: fork[name] for name in ("p", "budget", "gate_path", "method")},
                "K_layers": list(k_layers), "E_layers": list(e_layers),
                "page_ids": {gid: list(ids) for gid, ids in fork["page_ids"].items()},
                "main_pages_after": main_pages, "compressed_pages_after": compressed_pages,
                # Immutable snapshots are shared until the last session releases them.
                "recurrent": parent["recurrent"], "parent": parent_key,
                "probe_scores": {}, "probe_seconds": {}, "kvzip_coverage": None,
            }
            created.append(key)
            output[key] = {
                "K_layers": list(k_layers), "E_layers": list(e_layers),
                "main_pages_after": main_pages, "compressed_pages_after": compressed_pages,
                "gather_seconds": time.perf_counter() - started,
            }
        return {"forks": output, "error": None}
    except Exception as exc:
        if runner.device.type == "cuda":
            torch.cuda.synchronize(runner.device)
        for key in created:
            WORKER_SESSIONS.pop(key, None)
        # Return errors as data so MultiprocExecutor drains every rank's reply
        # before the engine issues rollback RPCs.
        return {"forks": {}, "error": f"{type(exc).__name__}: {exc}"}


def _recurrent_layers(runner):
    cached = getattr(runner, "_q38_kvc_recurrent_layers", None)
    if cached is not None:
        return cached
    from vllm.v1.kv_cache_interface import MambaSpec

    contexts = runner.compilation_config.static_forward_context
    cached = []
    for gid, group in enumerate(runner.kv_cache_config.kv_cache_groups):
        if not isinstance(group.kv_cache_spec, MambaSpec):
            continue
        assert len(group.layer_names) == 1, group.layer_names
        name = group.layer_names[0]
        layer = contexts[name]
        kv = layer.kv_cache
        assert isinstance(kv, (list, tuple))
        assert len(kv) == len(group.kv_cache_spec.shapes)
        cached.append((name, layer, gid))
    assert len(cached) == len(LINEAR_LAYERS) + 1, [
        name for name, _, _ in cached
    ]
    runner._q38_kvc_recurrent_layers = cached
    return cached


@torch.no_grad()
def _snapshot_recurrent(runner, req_id, state):
    session_cfg = state["session"]
    if session_cfg is None or session_cfg["op"] != "create":
        return
    session = WORKER_SESSIONS[session_cfg["key"]]
    assert session["request_id"] == req_id
    req_index = runner.req_states.req_id_to_index[req_id]
    snapshots = {}
    for name, layer, gid in _recurrent_layers(runner):
        assert int(runner.block_tables.num_blocks.np[gid, req_index]) == 1
        block_id = int(
            runner.block_tables.block_tables[gid].gpu[req_index, 0].item()
        )
        snapshots[name] = tuple(
            cache[block_id].clone() for cache in layer.kv_cache
        )
    session["recurrent"] = snapshots


@torch.no_grad()
def _restore_recurrent(runner, req_id, state):
    session = WORKER_SESSIONS[state["session"]["key"]]
    layers = _recurrent_layers(runner)
    assert set(session["recurrent"]) == {name for name, _, _ in layers}
    req_index = runner.req_states.req_id_to_index[req_id]
    for name, layer, gid in layers:
        assert int(runner.block_tables.num_blocks.np[gid, req_index]) == 1
        block_id = int(
            runner.block_tables.block_tables[gid].gpu[req_index, 0].item()
        )
        values = session["recurrent"][name]
        assert len(values) == len(layer.kv_cache)
        for cache, value in zip(layer.kv_cache, values):
            cache[block_id].copy_(value)
    for _, _, raw_info in _cache_layers(runner):
        _, raw_layer, raw_gid = raw_info
        assert int(runner.block_tables.num_blocks.np[raw_gid, req_index]) == 1
        block_id = int(
            runner.block_tables.block_tables[raw_gid].gpu[req_index, 0].item()
        )
        raw_layer.kv_cache[block_id].zero_()
