import re

from . import SESSIONS, check_engine_config
from .scorer import FULL_LAYERS, context_hash, parse_kvc

_FULL_INDEX = {layer: i for i, layer in enumerate(FULL_LAYERS)}
_KVC_MANAGER = None


def _states(manager):
    state = getattr(manager, "_kvc_states", None)
    if state is None:
        state = manager._kvc_states = {}
    return state


def _session_cfg(request):
    extra = getattr(request.sampling_params, "extra_args", None)
    cfg = extra.get("kvc") if isinstance(extra, dict) else None
    session = cfg.get("session") if isinstance(cfg, dict) else None
    return session if isinstance(session, dict) else None


def _state(manager, request, vllm_config=None):
    global _KVC_MANAGER
    _KVC_MANAGER = manager
    states = _states(manager)
    state = states.get(request.request_id)
    if state is None:
        state = parse_kvc(request.sampling_params, request.num_prompt_tokens)
        if state is not None:
            assert vllm_config is not None
            check_engine_config(vllm_config)
            states[request.request_id] = state
            session_cfg = state.get("session")
            if session_cfg is not None and session_cfg["op"] == "create":
                key = session_cfg["key"]
                forks = state["forks"]
                keys = [key] + [fork["key"] for fork in forks]
                if len(set(keys)) != len(keys):
                    raise ValueError(f"kvc session keys must be distinct: {keys}")
                existing = next((value for value in keys if value in SESSIONS), None)
                if existing is not None:
                    raise ValueError(
                        f"kvc session {existing!r} already exists; release it first"
                    )
                ctx_hash = context_hash(request.prompt_token_ids, state["n"])
                SESSIONS[key] = {
                    "n": state["n"],
                    "prot": state["prot"],
                    "p": state["p"],
                    "budget": state["budget"],
                    "K_layers": list(state["K_layers"]),
                    "E_layers": list(state["E_layers"]),
                    "ctx_hash": ctx_hash,
                    "blocks": {},
                    "in_flight": request.request_id,
                }
                for fork in forks:
                    SESSIONS[fork["key"]] = {
                        "n": state["n"],
                        "prot": state["prot"],
                        "p": fork["p"],
                        "budget": fork["budget"],
                        "K_layers": list(fork["K_layers"]),
                        "E_layers": list(fork["E_layers"]),
                        "ctx_hash": ctx_hash,
                        "blocks": {},
                        "in_flight": request.request_id,
                        "parent": key,
                    }
    return state


def _group_layers(manager):
    layers = getattr(manager, "_kvc_group_layers", None)
    if layers is None:
        layers = []
        for group in manager.kv_cache_config.kv_cache_groups:
            assert len(group.layer_names) == 1, (
                f"kvc requires one layer per KV group, got {group.layer_names}"
            )
            match = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", group.layer_names[0])
            assert match is not None, f"kvc cannot parse layer {group.layer_names[0]}"
            layers.append(int(match.group(1)))
        manager._kvc_group_layers = layers
    return layers


def _attention_gids(manager):
    return [
        gid for gid, layer in enumerate(_group_layers(manager)) if layer in _FULL_INDEX
    ]


def _compacted_state(coordinator, request_id):
    manager = getattr(coordinator, "_kvc_manager", None)
    if manager is None:
        return None
    state = getattr(manager, "_kvc_states", {}).get(request_id)
    return state if state is not None and state["compacted"] else None


def _reduction(coordinator, gid, state):
    layer = _group_layers(coordinator._kvc_manager)[gid]
    fi = _FULL_INDEX.get(layer)
    return state["E_layers"][fi] if fi is not None else state["E"]


def release_session(key):
    if key not in SESSIONS:
        raise KeyError(f"unknown kvc session {key!r}")
    session = SESSIONS[key]
    if session["in_flight"] is not None:
        raise RuntimeError(
            f"kvc session {key!r} is in flight as {session['in_flight']}"
        )
    if _KVC_MANAGER is None:
        raise RuntimeError("kvc session manager is unavailable")
    blocks = [
        block
        for gid in _attention_gids(_KVC_MANAGER)
        for block in session["blocks"].get(gid, [])
    ]
    _KVC_MANAGER.block_pool.free_blocks(reversed(blocks))
    del SESSIONS[key]


def allocate_fork(parent_key, fork):
    """Allocate only attention blocks; workers receive integer IDs, never blocks.

    GDN states are worker-owned snapshots; reuse allocates its own GDN slots.
    """
    if _KVC_MANAGER is None:
        raise RuntimeError("kvc session manager is unavailable")
    parent = SESSIONS[parent_key]
    pool = _KVC_MANAGER.block_pool
    allocated = []
    blocks_by_gid = {}
    try:
        for gid, layer in sorted(
            enumerate(_group_layers(_KVC_MANAGER)), key=lambda item: item[1]
        ):
            fi = _FULL_INDEX.get(layer)
            if fi is None:
                continue
            block_size = _KVC_MANAGER.coordinator.single_type_managers[gid].block_size
            need = -(-fork["K_layers"][fi] // block_size)
            free = pool.get_num_free_blocks()
            if free < need:
                raise RuntimeError(
                    f"kvc fork {fork['key']!r} layer {fi}: need {need} blocks, free {free}"
                )
            blocks = pool.get_new_blocks(need)
            allocated.extend(blocks)
            blocks_by_gid[gid] = blocks
    except BaseException:
        pool.free_blocks(reversed(allocated))
        raise
    SESSIONS[fork["key"]] = {
        "n": parent["n"], "prot": parent["prot"],
        "p": fork["p"], "budget": fork["budget"],
        "K_layers": list(fork["K_layers"]), "E_layers": list(fork["E_layers"]),
        "ctx_hash": parent["ctx_hash"], "blocks": blocks_by_gid,
        "in_flight": None, "parent": parent_key,
    }
    return {gid: [block.block_id for block in blocks] for gid, blocks in blocks_by_gid.items()}


def _schedule_forks(self, output):
    # Scheduler.schedule advances num_computed_tokens before returning
    # (vLLM v1/core/sched/scheduler.py:1379). Ship inline forks' IDs with
    # the boundary step, including when it is a cached/chunked request.
    inline = {}
    allocated = []
    try:
        for req_id in output.num_scheduled_tokens:
            state = _states(self.kv_cache_manager).get(req_id)
            if (state is None or state["compacted"] or not state["forks"]
                    or self.requests[req_id].num_computed_tokens != state["n"]):
                continue
            parent_key = state["session"]["key"]
            inline[req_id] = []
            for fork in state["forks"]:
                ids = allocate_fork(parent_key, fork)
                allocated.append(fork["key"])
                SESSIONS[fork["key"]]["in_flight"] = req_id
                inline[req_id].append({**fork, "block_ids": ids})
    except BaseException:
        for key in reversed(allocated):
            SESSIONS[key]["in_flight"] = None
            release_session(key)
        raise
    # SchedulerOutput is a pickled dataclass in MultiprocExecutor.
    output._kvc_forks = inline


def patch_scheduler() -> None:
    from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager

    original_schedule = Scheduler.schedule
    original_reserve = Scheduler._reserve_prefill_lookahead
    original_preempt = Scheduler._preempt_request
    original_get_computed = KVCacheManager.get_computed_blocks
    original_allocate = KVCacheManager.allocate_slots
    original_free = KVCacheManager.free
    original_allocate_computed = (
        KVCacheCoordinatorNoPrefixCache.allocate_new_computed_blocks
    )

    def schedule(self, *args, **kwargs):
        output = original_schedule(self, *args, **kwargs)
        _schedule_forks(self, output)
        return output

    def reserve(self, request, num_computed_tokens, num_new_tokens):
        cfg = _state(self.kv_cache_manager, request, self.vllm_config)
        if cfg is not None:
            check_engine_config(self.vllm_config)
        if (
            cfg is not None
            and num_computed_tokens < cfg["n"] < num_computed_tokens + num_new_tokens
        ):
            num_new_tokens = cfg["n"] - num_computed_tokens
        if cfg is not None:
            remaining = cfg["n"] - (num_computed_tokens + num_new_tokens)
            if remaining == 1 and num_new_tokens >= 2:
                num_new_tokens -= 1
        return original_reserve(
            self, request, num_computed_tokens, num_new_tokens
        )

    def preempt(self, request, *args, **kwargs):
        state = getattr(self.kv_cache_manager, "_kvc_states", {}).get(
            request.request_id
        )
        if state is not None and (state["compacted"] or state.get("session")):
            raise RuntimeError(
                f"kvc request {request.request_id} was preempted; "
                "session resumption is unsupported"
            )
        return original_preempt(self, request, *args, **kwargs)

    def get_computed_blocks(self, request):
        global _KVC_MANAGER
        session_cfg = _session_cfg(request)
        if session_cfg is None or session_cfg.get("op") != "reuse":
            return original_get_computed(self, request)
        key = session_cfg.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError(f"invalid kvc session key: {key!r}")
        session = SESSIONS.get(key)
        if session is None:
            raise KeyError(f"unknown kvc session {key!r}")
        if not session["blocks"]:
            raise RuntimeError(f"kvc session {key!r} is not ready")
        actual = context_hash(request.prompt_token_ids, session["n"])
        if actual != session["ctx_hash"]:
            raise ValueError(
                f"kvc session {key!r} context hash mismatch: "
                f"{actual} != {session['ctx_hash']}"
            )
        in_flight = session["in_flight"]
        if in_flight not in (None, request.request_id):
            raise RuntimeError(
                f"kvc session {key!r} is in flight as {in_flight}"
            )
        state = parse_kvc(request.sampling_params, request.num_prompt_tokens)
        _states(self)[request.request_id] = state
        session["in_flight"] = request.request_id
        _KVC_MANAGER = self
        attention_gids = set(_attention_gids(self))
        assert len(self.coordinator.single_type_managers) == 64
        blocks = tuple(
            list(session["blocks"][gid]) if gid in attention_gids else []
            for gid in range(64)
        )
        return self.create_kv_cache_blocks(blocks), session["n"], 0

    def allocate(self, request, num_new_tokens, *args, **kwargs):
        global _KVC_MANAGER
        _KVC_MANAGER = self
        self.coordinator._kvc_manager = self
        state = _state(self, request)
        if state is None:
            return original_allocate(self, request, num_new_tokens, *args, **kwargs)
        has_blocks = any(
            manager.req_to_blocks.get(request.request_id)
            for manager in self.coordinator.single_type_managers
        )
        first_reuse = (
            state.get("session") is not None
            and state["session"]["op"] == "reuse"
            and kwargs.get("num_new_computed_tokens") == state["n"]
            and not has_blocks
        )
        if state["compacted"] and request.num_computed_tokens == 0 and not first_reuse:
            raise RuntimeError(
                f"kvc request {request.request_id} was re-scheduled from zero "
                "after compaction; preemption is unsupported"
            )
        if request.num_computed_tokens >= state["n"] and not state["compacted"]:
            assert request.num_in_flight_tokens == 0, (
                "kvc requires async_scheduling=False (in-flight tokens present)"
            )
            state["compacted"] = True
            layers = _group_layers(self)
            for gid, manager in enumerate(self.coordinator.single_type_managers):
                fi = _FULL_INDEX.get(layers[gid])
                if fi is None:
                    continue
                blocks = manager.req_to_blocks[request.request_id]
                keep_blocks = -(-state["K_layers"][fi] // manager.block_size)
                tail = blocks[keep_blocks:]
                self.block_pool.free_blocks(reversed(tail))
                del blocks[keep_blocks:]

            session_cfg = state.get("session")
            if session_cfg is not None and session_cfg["op"] == "create":
                session = SESSIONS[session_cfg["key"]]
                assert session["in_flight"] == request.request_id
                session["blocks"] = {
                    gid: list(self.coordinator.single_type_managers[gid].req_to_blocks[request.request_id])
                    for gid in _attention_gids(self)
                }
                # This scheduling step follows a successful, synchronous worker
                # boundary forward, including GDN snapshots and inline copies.
                for fork in state["forks"]:
                    SESSIONS[fork["key"]]["in_flight"] = None

        return original_allocate(self, request, num_new_tokens, *args, **kwargs)

    def allocate_new_computed_blocks(
        self,
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    ):
        state = _compacted_state(self, request_id)
        session_cfg = state.get("session") if state is not None else None
        if session_cfg is None or session_cfg["op"] != "reuse":
            return original_allocate_computed(
                self,
                request_id,
                new_computed_blocks,
                num_local_computed_tokens,
                num_external_computed_tokens,
            )
        assert num_local_computed_tokens == state["n"]
        assert num_external_computed_tokens == 0
        session = SESSIONS[session_cfg["key"]]
        attention_gids = set(_attention_gids(self._kvc_manager))
        for gid, manager in enumerate(self.single_type_managers):
            blocks = new_computed_blocks[gid]
            if gid in attention_gids:
                retained = session["blocks"][gid]
                assert len(blocks) == len(retained)
                assert all(a is b for a, b in zip(blocks, retained))
                manager.req_to_blocks[request_id].extend(blocks)
            else:
                assert not blocks

    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        num_encoder_tokens,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
    ):
        state = _compacted_state(self, request_id)
        total = 0
        for gid, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                total += manager.get_num_blocks_to_allocate(
                    request_id,
                    num_encoder_tokens,
                    [],
                    0,
                    0,
                    num_encoder_tokens,
                    apply_admission_cap=apply_admission_cap,
                )
                continue
            d = _reduction(self, gid, state) if state is not None else 0
            total += manager.get_num_blocks_to_allocate(
                request_id,
                num_tokens - d,
                new_computed_blocks[gid],
                total_computed_tokens - d,
                num_local_computed_tokens - d,
                num_tokens_main_model - d,
                apply_admission_cap=apply_admission_cap,
            )
        return total

    def allocate_new_blocks(
        self,
        request_id,
        num_tokens,
        num_tokens_main_model,
        num_encoder_tokens=0,
    ):
        state = _compacted_state(self, request_id)
        out = []
        for gid, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                manager_tokens = num_encoder_tokens
                manager_main_tokens = num_tokens_main_model
            else:
                d = _reduction(self, gid, state) if state is not None else 0
                manager_tokens = num_tokens - d
                manager_main_tokens = num_tokens_main_model - d
            out.append(
                manager.allocate_new_blocks(
                    request_id, manager_tokens, manager_main_tokens
                )
            )
        return tuple(out)

    def remove_skipped_blocks(
        self, request_id, processed_computed_tokens, num_prompt_tokens=None
    ):
        state = _compacted_state(self, request_id)
        for gid, manager in enumerate(self.single_type_managers):
            d = _reduction(self, gid, state) if state is not None else 0
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens - d, num_prompt_tokens
            )

    def free(self, request):
        state = getattr(self, "_kvc_states", {}).get(request.request_id)
        session_cfg = state.get("session") if state is not None else None
        session = SESSIONS.get(session_cfg["key"]) if session_cfg else None
        retained = bool(session and session["blocks"])
        if retained:
            for gid in _attention_gids(self):
                blocks = self.coordinator.single_type_managers[gid].req_to_blocks[
                    request.request_id
                ]
                saved = session["blocks"][gid]
                r = len(saved)
                assert all(a is b for a, b in zip(blocks[:r], saved))
                del blocks[:r]
        try:
            return original_free(self, request)
        finally:
            if session is not None and session["in_flight"] == request.request_id:
                if retained:
                    session["in_flight"] = None
                else:
                    primary = session_cfg["key"]
                    SESSIONS.pop(primary, None)
                    if session_cfg["op"] == "create":
                        for fork_key, fork in list(SESSIONS.items()):
                            if fork.get("parent") == primary:
                                fork["in_flight"] = None
                                release_session(fork_key)
            getattr(self, "_kvc_states", {}).pop(request.request_id, None)

    Scheduler.schedule = schedule
    Scheduler._reserve_prefill_lookahead = reserve
    Scheduler._preempt_request = preempt
    KVCacheManager.get_computed_blocks = get_computed_blocks
    KVCacheManager.allocate_slots = allocate
    KVCacheManager.free = free
    KVCacheCoordinatorNoPrefixCache.allocate_new_computed_blocks = (
        allocate_new_computed_blocks
    )
    KVCacheCoordinatorNoPrefixCache.get_num_blocks_to_allocate = (
        get_num_blocks_to_allocate
    )
    KVCacheCoordinatorNoPrefixCache.allocate_new_blocks = allocate_new_blocks
    KVCacheCoordinatorNoPrefixCache.remove_skipped_blocks = remove_skipped_blocks
