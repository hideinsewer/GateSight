"""TP head layout and collectives; TP=1 never enters a collective.

QSA indexer logits/keys are replicated. Main Q heads and GDN value heads are
contiguous TP slices. Main KV heads are split at TP=2; ranks r at TP>2 hold
global KV head r // (TP / 2), with different query heads on each replica.

vLLM c5d840ff6 + docker/patches: qwen4_exp/nvidia/qsa.py:207-238 defines the QKV partition;
mamba/gdn/qwen_gdn_linear_attn.py:568-573,620-625,1432-1440 splits the GDN
projections and the intercepted fused_post_conv_prep signals by TP rank.
"""

import torch

from .scorer import NUM_GDN_HEADS, NUM_KV_HEADS, NUM_QUERY_HEADS
from .tri_math import build_cs, pair_components


def rank_size():
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
    )

    return get_tensor_model_parallel_rank(), get_tensor_model_parallel_world_size()


def head_range(heads, rank, size):
    assert 0 <= rank < size and heads % size == 0, (heads, rank, size)
    width = heads // size
    return rank * width, (rank + 1) * width


def local_heads(heads):
    _, size = rank_size()
    if heads == NUM_KV_HEADS and size > heads:
        assert size % heads == 0
        return 1
    assert heads % size == 0
    return heads // size


def all_gather(values, dim):
    from vllm.distributed import get_tp_group

    return get_tp_group().all_gather(values.contiguous(), dim=dim)


def broadcast(values):
    from vllm.distributed import get_tp_group

    get_tp_group().broadcast(values, src=0)
    return values


def sync_from_rank0(values, device):
    """Replace every rank's score array by rank 0's copy; a TP=1 no-op.

    Flash-Next selects one QSA token list shared by all heads, so every rank
    must select exactly the same tokens. The gathered inputs already agree on
    all ranks; the broadcast removes any dependence on kernel determinism.
    """
    _, size = rank_size()
    if size == 1:
        return values
    is_tensor = torch.is_tensor(values)
    tensor = (values if is_tensor else torch.as_tensor(values)).to(device).contiguous()
    broadcast(tensor)
    return tensor if is_tensor else tensor.cpu().numpy()


def gather_gdn_features(values):
    # Called on at most the scorer's preceding GDN window (normally 6 layers).
    if values.shape[2] == NUM_GDN_HEADS:
        return values
    assert values.shape[2] == local_heads(NUM_GDN_HEADS)
    return all_gather(values, 2)


def distinct_kv_scores(heads, replica_op="max"):
    """Gather [local KV heads, tokens], combine replicas by global head index.

    SnapKV averages the disjoint query-head means of each KV replica. Tri and
    KVzip take their query-head maximum; KeyDiff replicas have identical scores.
    This leaves each of the two global KV heads present exactly once.
    """
    _, size = rank_size()
    assert heads.shape[0] == local_heads(NUM_KV_HEADS)
    if size == 1:
        return heads
    gathered = all_gather(heads, 0)
    if size <= NUM_KV_HEADS:
        return gathered
    grouped = gathered.reshape(NUM_KV_HEADS, size // NUM_KV_HEADS, *heads.shape[1:])
    assert replica_op in ("mean", "max")
    return grouped.mean(1) if replica_op == "mean" else grouped.amax(1)


def shared_kv_scores(heads, replica_op="max"):
    return distinct_kv_scores(heads, replica_op).amax(0)


def query_metadata():
    rank, size = rank_size()
    return {
        "rank": rank,
        "size": size,
        "query_head_range": head_range(NUM_QUERY_HEADS, rank, size),
    }


def record_metadata(feats):
    meta = query_metadata()
    replicated = feats is not None and feats.shape[2] == NUM_GDN_HEADS
    meta["gdn_replicated"] = replicated
    meta["gdn_head_range"] = (0, NUM_GDN_HEADS) if replicated else head_range(
        NUM_GDN_HEADS, meta["rank"], meta["size"]
    )
    return meta


def tri_pair_components(queries, positions):
    """The existing Tri calibration formula, accepting a TP query-head slice."""
    assert queries.ndim == 3 and queries.shape[-1] == 256
    if positions.ndim == 2:
        assert torch.all(positions == positions[:1]), "text MRoPE axes differ"
        positions = positions[0]
    assert positions.ndim == 1 and positions.numel() == queries.shape[0]
    bands = torch.arange(32, device=queries.device, dtype=torch.float64)
    omega = 1e7 ** (-2 * bands / 64)
    phase = positions.to(torch.float64)[:, None] * omega[None]
    cos = phase.cos().to(torch.float32)[:, None]
    sin = phase.sin().to(torch.float32)[:, None]
    real = queries[..., :32].float() * cos + queries[..., 32:64].float() * sin
    imag = -queries[..., :32].float() * sin + queries[..., 32:64].float() * cos
    return (
        torch.cat((real, queries[..., 64:160].float()), dim=-1),
        torch.cat((imag, queries[..., 160:256].float()), dim=-1),
    )


def tri_head_scores(keys, q_mean_real, q_mean_imag, q_abs_mean, bf16=True):
    """TriAttention's unchanged formula before the shared KV-head maximum.

    tri_math's public helpers require 24 query heads; keep that TP=1 API intact
    and evaluate the same weights and matmuls on each TP slice here.
    """
    assert keys.ndim == 3 and keys.shape[0] > 0 and keys.shape[-1] == 256
    query_heads = q_mean_real.shape[0]
    assert q_mean_real.shape == q_mean_imag.shape == q_abs_mean.shape == (query_heads, 128)
    kv_heads = keys.shape[1]
    assert query_heads % kv_heads == 0
    groups = query_heads // kv_heads
    c, s = build_cs(keys.shape[0] - 1, q_mean_real.device, q_mean_real.dtype)
    w_re = q_mean_real * c - q_mean_imag * s
    w_im = q_mean_imag * c + q_mean_real * s
    w = q_mean_real.new_empty((query_heads, 256))
    w[:, :32], w[:, 32:64] = w_re[:, :32], w_im[:, :32]
    w[:, 64:160], w[:, 160:256] = w_re[:, 32:], w_im[:, 32:]
    extra = q_abs_mean - torch.sqrt(q_mean_real.square() + q_mean_imag.square())
    key_values = keys.to(torch.bfloat16 if bf16 else w.dtype)
    trig = torch.matmul(
        key_values.permute(1, 0, 2),
        w.reshape(kv_heads, groups, 256).permute(0, 2, 1).to(key_values.dtype),
    )
    if bf16:
        trig = trig.float()
    key_re, key_im = pair_components(key_values.float() if bf16 else key_values)
    key_abs = torch.sqrt(key_re.square() + key_im.square())
    mlr = torch.matmul(
        key_abs.permute(1, 0, 2),
        extra.reshape(kv_heads, groups, 128).permute(0, 2, 1),
    )
    return (trig + mlr).amax(2)


def keydiff_head_scores(keys):
    """KeyDiff before its shared KV-head maximum, for any local head count."""
    assert keys.ndim == 3 and keys.shape[0] > 0 and keys.shape[-1] == 256
    values = keys.float()
    anchor = values.mean(dim=0, keepdim=True)
    cosine = (values * anchor).sum(dim=-1) / (
        values.norm(dim=-1) * anchor.norm(dim=-1) + 1e-6
    )
    return (-cosine).transpose(0, 1)
