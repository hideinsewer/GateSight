"""QSA-aware post-prefill KV compaction for Qwen3.8-Flash-Next."""

import os

STATS: dict[str, dict] = {}
RECORDS: dict[str, dict] = {}
SESSIONS: dict[str, dict] = {}
_REGISTERED = False
_CONFIG_CHECKED = False
_GROUPS_PATCHED = False


def release_session(llm, key: str) -> None:
    from . import rpc, scheduler_patch

    scheduler_patch.releasable_session(key)
    llm.collective_rpc(rpc.release_session_worker, args=(key,))
    scheduler_patch.release_session(key)


def fork_session(llm, parent_key: str, forks: list[dict]) -> dict[str, dict]:
    from .scheduler_patch import _KVC_MANAGER
    from .sessions import fork_session as _fork_session

    return _fork_session(llm, _KVC_MANAGER, parent_key, forks)


def pop_stats(llm, request_id):
    from . import rpc

    replies = llm.collective_rpc(rpc.pop_stats, args=(request_id,))
    assert replies and all(reply is not None for reply in replies), request_id
    for field in ("K_layers", "E_layers", "main_pages_after", "compressed_pages_after"):
        assert all(reply[field] == replies[0][field] for reply in replies), field
    return replies[0]


def probe_seconds(llm, key, method):
    from . import rpc

    replies = llm.collective_rpc(rpc.probe_seconds, args=(key, method))
    assert replies and all(reply is not None for reply in replies), (key, method)
    return replies[0]


def assemble_record(replies):
    from .rpc import assemble_record as _assemble_record

    return _assemble_record(replies)


def pop_record(llm, request_id):
    from . import rpc

    return assemble_record(llm.collective_rpc(rpc.pop_record, args=(request_id,)))


def tri_stats(llm, request_id):
    from . import rpc

    return rpc.assemble_tri_stats(llm.collective_rpc(rpc.dump_tri_stats, args=(request_id,)))


def check_engine_config(vllm_config) -> None:
    global _CONFIG_CHECKED
    if _CONFIG_CHECKED:
        return
    checks = {
        "enable_prefix_caching=False": (
            vllm_config.cache_config.enable_prefix_caching is False
        ),
        "async_scheduling=False": (
            vllm_config.scheduler_config.async_scheduling is False
        ),
        "max_num_seqs=1": vllm_config.scheduler_config.max_num_seqs == 1,
        "no speculative decoding": vllm_config.speculative_config is None,
        "pipeline_parallel_size=1": (
            vllm_config.parallel_config.pipeline_parallel_size == 1
        ),
        "tensor_parallel_size>=1": (
            vllm_config.parallel_config.tensor_parallel_size >= 1
        ),
        "mamba_cache_mode='none'": (
            vllm_config.cache_config.mamba_cache_mode == "none"
        ),
        "enforce_eager=True": vllm_config.model_config.enforce_eager is True,
        "V2 model runner": vllm_config.use_v2_model_runner is True,
    }
    failed = [name for name, ok in checks.items() if not ok]
    assert not failed, "qwen38next kvc requires " + ", ".join(failed)
    config = vllm_config.model_config.hf_text_config
    assert config.num_hidden_layers == 48
    assert config.num_key_value_heads == 2
    assert config.linear_num_value_heads == 48
    from .scorer import QSA_BLOCK_SIZE

    assert config.indexer_compress_ratio == QSA_BLOCK_SIZE
    assert config.layer_types == [
        "full_attention" if i % 4 == 3 else "linear_attention"
        for i in range(48)
    ]
    _CONFIG_CHECKED = True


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
    if "qwen38next_kvc" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return
    if _REGISTERED:
        return
    patch_kv_cache_groups()
    from .scheduler_patch import patch_scheduler
    from .worker_patch import patch_worker

    patch_scheduler()
    patch_worker()
    _REGISTERED = True
