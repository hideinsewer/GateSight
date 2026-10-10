from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_coordinator import KVCacheCoordinatorNoPrefixCache
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import CrossAttentionManager

from . import SESSIONS, check_engine_config
from .scorer import FULL_LAYERS, context_hash, parse_kvc
from .sessions import _group_info

_FULL_INDEX = {layer: i for i, layer in enumerate(FULL_LAYERS)}
_KVC_MANAGER = None


def _states(manager):
    states = getattr(manager, "_q38_kvc_states", None)
    if states is None:
        states = manager._q38_kvc_states = {}
    return states


def _session_cfg(request):
    extra = getattr(request.sampling_params, "extra_args", None)
    cfg = extra.get("kvc") if isinstance(extra, dict) else None
    session = cfg.get("session") if isinstance(cfg, dict) else None
    return session if isinstance(session, dict) else None


def _retained_gids(manager):
    return [
        gid
        for gid, (_, kind) in enumerate(_group_info(manager))
        if kind in ("main", "compressed")
    ]


def _pages_by_kind(manager, blocks, wanted):
    by_layer = {
        layer: len(blocks[gid])
        for gid, (layer, kind) in enumerate(_group_info(manager))
        if kind == wanted
    }
    return [by_layer[layer] for layer in FULL_LAYERS]


def _state(manager, request, vllm_config=None):
    global _KVC_MANAGER
    _KVC_MANAGER = manager
    states = _states(manager)
    state = states.get(request.request_id)
    if state is not None:
        return state
    state = parse_kvc(request.sampling_params, request.num_prompt_tokens)
    if state is None:
        return None
    assert vllm_config is not None
    check_engine_config(vllm_config)
    session_cfg = state["session"]
    if session_cfg is not None and session_cfg["op"] == "create":
        key = session_cfg["key"]
        if key in SESSIONS:
            raise ValueError(
                f"qwen38next session {key!r} already exists; release it first"
            )
        SESSIONS[key] = {
            "n": state["n"],
            "p": state["p"],
            "prot": state["prot"],
            "protect_requested": state["protect_requested"],
            "budget": state["budget"],
            "gate_path": state["gate_path"],
            "method": state["method"],
            "K_layers": list(state["K_layers"]),
            "E_layers": list(state["E_layers"]),
            "ctx_hash": context_hash(request.prompt_token_ids, state["n"]),
            "blocks": {},
            "ready": False,
            "in_flight": request.request_id,
        }
    states[request.request_id] = state
    return state


def _seal_request(manager, request, state):
    """Trim the request to its retained pages and publish a create-session.

    Runs at the compaction boundary. Normally the scheduler reaches it through
    a later ``allocate_slots`` call, but a prefill that ends exactly at
    ``compact_at`` needs no further allocation, so ``free`` calls this too
    before the request's pages are handed back to the pool. Idempotent: the
    ``state["compacted"]`` flag is set first and checked by both callers.
    """
    if state["compacted"] or request.num_computed_tokens < state["n"]:
        return None
    assert request.num_in_flight_tokens == 0
    state["compacted"] = True
    for gid, (layer, kind) in enumerate(_group_info(manager)):
        if kind not in ("main", "compressed"):
            continue
        layer_manager = manager.coordinator.single_type_managers[gid]
        blocks = layer_manager.req_to_blocks[request.request_id]
        keep_blocks = cdiv(
            state["K_layers"][_FULL_INDEX[layer]], layer_manager.block_size
        )
        manager.block_pool.free_blocks(reversed(blocks[keep_blocks:]))
        del blocks[keep_blocks:]
    session_cfg = state["session"]
    if session_cfg is None or session_cfg["op"] != "create":
        return None
    session = SESSIONS[session_cfg["key"]]
    assert session["in_flight"] == request.request_id
    # The previous synchronous worker step captured recurrent state
    # before returning. Only readiness crosses this boundary.
    session["ready"] = True
    session["blocks"] = {
        gid: list(
            manager.coordinator.single_type_managers[gid].req_to_blocks[
                request.request_id
            ]
        )
        for gid in _retained_gids(manager)
    }
    session["main_pages_after"] = _pages_by_kind(manager, session["blocks"], "main")
    session["compressed_pages_after"] = _pages_by_kind(
        manager, session["blocks"], "compressed"
    )
    return session


def _compacted_state(coordinator, request_id):
    manager = getattr(coordinator, "_q38_kvc_manager", None)
    if manager is None:
        return None
    state = getattr(manager, "_q38_kvc_states", {}).get(request_id)
    return state if state is not None and state["compacted"] else None


def _reduction(coordinator, gid, state):
    if state is None:
        return 0
    layer, kind = _group_info(coordinator._q38_kvc_manager)[gid]
    if kind not in ("main", "compressed"):
        return 0
    return state["E_layers"][_FULL_INDEX[layer]]


def releasable_session(key):
    session = SESSIONS.get(key)
    if session is None:
        raise KeyError(f"unknown qwen38next session {key!r}")
    if session["in_flight"] is not None:
        raise RuntimeError(
            f"qwen38next session {key!r} is in flight as {session['in_flight']}"
        )
    if _KVC_MANAGER is None:
        raise RuntimeError("qwen38next session manager is unavailable")
    return session


def release_session(key):
    session = releasable_session(key)
    blocks = [block for values in session["blocks"].values() for block in values]
    _KVC_MANAGER.block_pool.free_blocks(reversed(blocks))
    del SESSIONS[key]


def patch_scheduler():
    original_reserve = Scheduler._reserve_prefill_lookahead
    original_preempt = Scheduler._preempt_request
    original_get_computed = KVCacheManager.get_computed_blocks
    original_allocate = KVCacheManager.allocate_slots
    original_free = KVCacheManager.free
    original_allocate_computed = (
        KVCacheCoordinatorNoPrefixCache.allocate_new_computed_blocks
    )

    def reserve(self, request, num_computed_tokens, num_new_tokens):
        state = _state(self.kv_cache_manager, request, self.vllm_config)
        if (
            state is not None
            and num_computed_tokens < state["n"] < num_computed_tokens + num_new_tokens
        ):
            num_new_tokens = state["n"] - num_computed_tokens
        if state is not None:
            remaining = state["n"] - (num_computed_tokens + num_new_tokens)
            if remaining == 1 and num_new_tokens >= 2:
                num_new_tokens -= 1
        return original_reserve(self, request, num_computed_tokens, num_new_tokens)

    def preempt(self, request, *args, **kwargs):
        state = getattr(self.kv_cache_manager, "_q38_kvc_states", {}).get(
            request.request_id
        )
        if state is not None and (state["compacted"] or state["session"]):
            raise RuntimeError(
                f"qwen38next session request {request.request_id} was preempted"
            )
        return original_preempt(self, request, *args, **kwargs)

    def get_computed_blocks(self, request):
        global _KVC_MANAGER
        session_cfg = _session_cfg(request)
        if session_cfg is None or session_cfg.get("op") != "reuse":
            return original_get_computed(self, request)
        key = session_cfg.get("key")
        if not isinstance(key, str) or not key:
            raise ValueError(f"invalid qwen38next session key: {key!r}")
        session = SESSIONS.get(key)
        if session is None:
            raise KeyError(f"unknown qwen38next session {key!r}")
        retained_gids = _retained_gids(self)
        if (
            set(session["blocks"]) != set(retained_gids)
            or not session["ready"]
        ):
            raise RuntimeError(f"qwen38next session {key!r} is not ready")
        actual = context_hash(request.prompt_token_ids, session["n"])
        if actual != session["ctx_hash"]:
            raise ValueError(
                f"qwen38next session {key!r} context hash mismatch: "
                f"{actual} != {session['ctx_hash']}"
            )
        if session["in_flight"] not in (None, request.request_id):
            raise RuntimeError(
                f"qwen38next session {key!r} is in flight as "
                f"{session['in_flight']}"
            )
        state = parse_kvc(request.sampling_params, request.num_prompt_tokens)
        _states(self)[request.request_id] = state
        session["in_flight"] = request.request_id
        _KVC_MANAGER = self
        self.coordinator._q38_kvc_manager = self
        retained = set(retained_gids)
        blocks = tuple(
            list(session["blocks"][gid]) if gid in retained else []
            for gid in range(len(self.coordinator.single_type_managers))
        )
        return self.create_kv_cache_blocks(blocks), session["n"], 0

    def allocate(self, request, num_new_tokens, *args, **kwargs):
        global _KVC_MANAGER
        _KVC_MANAGER = self
        self.coordinator._q38_kvc_manager = self
        state = _state(self, request)
        if state is None:
            return original_allocate(self, request, num_new_tokens, *args, **kwargs)
        has_blocks = any(
            manager.req_to_blocks.get(request.request_id)
            for manager in self.coordinator.single_type_managers
        )
        first_reuse = (
            state["session"] is not None
            and state["session"]["op"] == "reuse"
            and kwargs.get("num_new_computed_tokens") == state["n"]
            and not has_blocks
        )
        if state["compacted"] and request.num_computed_tokens == 0 and not first_reuse:
            raise RuntimeError(
                f"qwen38next request {request.request_id} resumed from zero"
            )
        _seal_request(self, request, state)
        return original_allocate(self, request, num_new_tokens, *args, **kwargs)

    def allocate_new_computed_blocks(
        self,
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    ):
        state = _compacted_state(self, request_id)
        session_cfg = state["session"] if state is not None else None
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
        retained_gids = set(_retained_gids(self._q38_kvc_manager))
        for gid, manager in enumerate(self.single_type_managers):
            blocks = new_computed_blocks[gid]
            if gid in retained_gids:
                saved = session["blocks"][gid]
                assert len(blocks) == len(saved)
                assert all(a is b for a, b in zip(blocks, saved))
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
            delta = _reduction(self, gid, state)
            total += manager.get_num_blocks_to_allocate(
                request_id,
                num_tokens - delta,
                new_computed_blocks[gid],
                total_computed_tokens - delta,
                num_local_computed_tokens - delta,
                num_tokens_main_model - delta,
                apply_admission_cap=apply_admission_cap,
            )
        return total

    def allocate_new_blocks(
        self, request_id, num_tokens, num_tokens_main_model, num_encoder_tokens=0
    ):
        state = _compacted_state(self, request_id)
        output = []
        for gid, manager in enumerate(self.single_type_managers):
            if isinstance(manager, CrossAttentionManager):
                manager_tokens = num_encoder_tokens
                manager_main = num_tokens_main_model
            else:
                delta = _reduction(self, gid, state)
                manager_tokens = num_tokens - delta
                manager_main = num_tokens_main_model - delta
            output.append(
                manager.allocate_new_blocks(request_id, manager_tokens, manager_main)
            )
        return tuple(output)

    def remove_skipped_blocks(
        self, request_id, processed_computed_tokens, num_prompt_tokens=None
    ):
        state = _compacted_state(self, request_id)
        for gid, manager in enumerate(self.single_type_managers):
            delta = _reduction(self, gid, state)
            manager.remove_skipped_blocks(
                request_id, processed_computed_tokens - delta, num_prompt_tokens
            )

    def free(self, request):
        state = getattr(self, "_q38_kvc_states", {}).get(request.request_id)
        if state is not None and not state["compacted"] and state["session"] is not None:
            # Last chance to seal a create-session: a prefill that ends exactly
            # at compact_at never triggers another allocate_slots call, so
            # without this the session would be dropped and a later fork would
            # fail with a confusing KeyError.
            _seal_request(self, request, state)
        session_cfg = state["session"] if state is not None else None
        session = SESSIONS.get(session_cfg["key"]) if session_cfg else None
        retained = bool(session and session["blocks"])
        if retained:
            for gid, saved in session["blocks"].items():
                blocks = self.coordinator.single_type_managers[gid].req_to_blocks[
                    request.request_id
                ]
                count = len(saved)
                assert all(a is b for a, b in zip(blocks[:count], saved))
                del blocks[:count]
        try:
            return original_free(self, request)
        finally:
            if session is not None and session["in_flight"] == request.request_id:
                if retained:
                    session["in_flight"] = None
                else:
                    SESSIONS.pop(session_cfg["key"], None)
            getattr(self, "_q38_kvc_states", {}).pop(request.request_id, None)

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
