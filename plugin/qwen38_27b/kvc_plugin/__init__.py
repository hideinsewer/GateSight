"""Post-prefill KV compaction plugin for vLLM 0.28.0."""

STATS: dict[str, dict] = {}  # Worker-local, read through pop_stats RPC.
SESSIONS: dict[str, dict] = {}  # Engine-only ownership of scheduler blocks.
_REGISTERED = False
_GROUPS_PATCHED = False


def pop_stats(llm, request_id: str) -> dict:
    from .worker_patch import pop_stats as _pop_stats

    replies = llm.collective_rpc(_pop_stats, args=(request_id,))
    assert replies and all(row is not None for row in replies), (
        f"missing kvc stats for request {request_id!r}"
    )
    _consistent(replies, ("K_layers", "E_layers", "n"))
    return replies[0]


def probe_seconds(llm, key: str, method: str | None = None):
    """Rank 0's probe seconds: one method's float, or the whole dict without a method."""
    from .worker_patch import probe_seconds as _probe_seconds

    return llm.collective_rpc(_probe_seconds, args=(key, method))[0]


def release_session(llm, key: str, *, if_idle: bool = False) -> None:
    from .worker_patch import release_session_worker
    from .scheduler_patch import release_session as _release_session

    # Preserve the evaluator's finally-block behavior without exposing state.
    if if_idle and (key not in SESSIONS or SESSIONS[key]["in_flight"] is not None):
        return
    session = SESSIONS.get(key)
    if session is None:
        raise KeyError(f"unknown kvc session {key!r}")
    if session["in_flight"] is not None:
        raise RuntimeError(f"kvc session {key!r} is in flight as {session['in_flight']}")
    llm.collective_rpc(release_session_worker, args=(key,))
    _release_session(key)


def _consistent(replies, fields):
    assert replies, "kvc RPC returned no worker results"
    for rank, reply in enumerate(replies[1:], 1):
        for field in fields:
            assert reply[field] == replies[0][field], (
                f"kvc rank {rank} disagrees on {field}: "
                f"{reply[field]} != {replies[0][field]}"
            )


def fork_session(llm, parent_key: str, forks: list[dict]) -> dict[str, dict]:
    from .scorer import budget_layers, is_score_budget, score_budget_layers, validate_fork
    from .scheduler_patch import allocate_fork, release_session as _release_session
    from .worker_patch import fork_scores_worker, fork_session_worker, release_session_worker

    assert isinstance(forks, list) and forks, f"invalid kvc forks: {forks!r}"
    parent = SESSIONS.get(parent_key)
    if parent is None:
        raise KeyError(f"unknown kvc session {parent_key!r}")
    assert parent["in_flight"] is None, f"kvc session {parent_key!r} is in flight"
    assert all(value == 0 for value in parent["E_layers"]), (
        "kvc fork_session requires a full p=1.0 parent"
    )
    keys = [fork.get("key") for fork in forks]
    assert all(isinstance(key, str) and key for key in keys)
    assert len(set(keys)) == len(keys) and all(key not in SESSIONS for key in keys)
    prepared = []
    for fork in forks:
        validate_fork(fork)
        p = float(fork["p"])
        if is_score_budget(fork["budget"]):
            replies = llm.collective_rpc(fork_scores_worker, args=(parent_key, fork))
            _consistent(replies, ("K_layers", "E_layers"))
            K, E = score_budget_layers(fork["budget"], replies[0]["scores"], parent["n"], parent["prot"], p)
            assert (K, E) == (replies[0]["K_layers"], replies[0]["E_layers"])
        else:
            K, E = budget_layers(parent["n"], parent["prot"], p, fork["budget"])
        prepared.append({**fork, "p": p, "K_layers": K, "E_layers": E})

    allocated = []
    try:
        for fork in prepared:
            fork["block_ids"] = allocate_fork(parent_key, fork)
            allocated.append(fork["key"])
        replies = llm.collective_rpc(fork_session_worker, args=(parent_key, prepared))
        assert replies and all(set(reply) == set(keys) for reply in replies)
        for fork in prepared:
            rows = [reply[fork["key"]] for reply in replies]
            _consistent(rows, ("K_layers", "E_layers", "n", "blocks_per_layer"))
            assert rows[0]["K_layers"] == fork["K_layers"]
            assert rows[0]["E_layers"] == fork["E_layers"]
        # Keep the existing public per-fork stats format.
        return {
            key: {field: replies[0][key][field] for field in (
                "K_layers", "blocks_per_layer", "gather_seconds"
            )}
            for key in keys
        }
    except BaseException as error:
        for key in reversed(allocated):
            try:
                llm.collective_rpc(release_session_worker, args=(key,))
            except Exception as cleanup_error:
                error.add_note(f"kvc worker cleanup for {key!r} failed: {cleanup_error}")
            finally:
                _release_session(key)
        raise


def check_engine_config(vllm_config) -> None:
    import os

    checks = {
        # pop_stats() needs a key that both sides agree on. Either the evaluator
        # passes cfg["stats_key"] (recommended: independent of vLLM's request ids,
        # signalled by KVC_STATS_KEYS=1), or it relies on vLLM keeping request ids
        # unrandomised (VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1, deprecated upstream
        # and removed in newer releases). Fail at engine start instead of mid-run.
        "KVC_STATS_KEYS=1 or VLLM_DISABLE_REQUEST_ID_RANDOMIZATION=1": (
            os.environ.get("KVC_STATS_KEYS") == "1"
            or os.environ.get("VLLM_DISABLE_REQUEST_ID_RANDOMIZATION") == "1"
        ),
        "enable_prefix_caching=False": vllm_config.cache_config.enable_prefix_caching
        is False,
        "async_scheduling=False": vllm_config.scheduler_config.async_scheduling
        is False,
        "no speculative decoding": vllm_config.speculative_config is None,
        "pipeline_parallel_size=1": (
            vllm_config.parallel_config.pipeline_parallel_size == 1
        ),
        "tensor_parallel_size in {1, 2, 4} (4 KV heads; TP > 4 replicates heads and is unsupported)": (
            vllm_config.parallel_config.tensor_parallel_size in (1, 2, 4)
        ),
        "mamba_cache_mode='none'": (
            vllm_config.cache_config.mamba_cache_mode == "none"
        ),
        "enforce_eager=True": vllm_config.model_config.enforce_eager is True,
    }
    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, "kvc plugin requires " + ", ".join(failed)


def patch_kv_cache_groups() -> None:
    global _GROUPS_PATCHED
    if _GROUPS_PATCHED:
        return

    import vllm.v1.core.kv_cache_utils as kv_utils

    original = kv_utils.get_kv_cache_groups

    def get_kv_cache_groups(vllm_config, kv_cache_spec):
        groups = original(vllm_config, kv_cache_spec)
        layers = [
            (name, group.is_eagle_group)
            for group in groups
            for name in group.layer_names
            if name in kv_cache_spec
        ]
        rebuilt = kv_utils.create_kv_cache_group_specs(
            kv_cache_spec, [[name] for name, _ in layers]
        )
        for group, (_, is_eagle_group) in zip(rebuilt, layers):
            group.is_eagle_group = is_eagle_group
        return rebuilt

    kv_utils.get_kv_cache_groups = get_kv_cache_groups
    _GROUPS_PATCHED = True


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    patch_kv_cache_groups()
    from .scheduler_patch import patch_scheduler
    from .worker_patch import patch_worker

    patch_scheduler()
    patch_worker()
    _REGISTERED = True
