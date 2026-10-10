"""Ungated joint-head LOO on the main attention's fixed, actual QSA support."""

import torch

KIND = "sparse_loo_token"
LABEL = "label_umax"


@torch.no_grad()
def output_weight(projection):
    """Return the rank-local W_O in [output, input] order, including FP8 scales.

    Labels use the checkpoint's linear W_O, as in the original BF16 recorder;
    they do not model input quantization/rounding of a counterfactual FP8 GEMM.
    Refuse packed kernel layouts instead of treating FP8 codes as real weights.
    """
    weight = projection.weight
    if weight.dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
        return weight.float()
    if weight.dtype not in (torch.float8_e4m3fn, torch.float8_e4m3fnuz):
        raise ValueError(f"unsupported packed W_O dtype for LOO: {weight.dtype}")
    method = projection.quant_method
    block = getattr(projection, "weight_block_size", None)
    block = block or getattr(method, "weight_block_size", None)
    scale = getattr(projection, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(projection, "weight_scale", None)
    if scale is None:
        raise ValueError("LOO requires FP8 W_O scales")
    if block:
        values = weight.float()
        if scale.dtype == torch.int32 and scale.ndim == 2:
            # Blackwell DeepGEMM stores four exponent bytes per int32 and may
            # expand the N dimension to per-row scales. Use its native decoder.
            from deep_gemm.utils.math import unpack_ue8m0_from_int

            scale = unpack_ue8m0_from_int(scale.contiguous())
            scale = scale[:, :(values.shape[1] + block[1] - 1) // block[1]]
            if scale.shape[0] == values.shape[0]:
                block = (1, block[1])
        if not scale.is_floating_point():
            raise ValueError("unsupported packed FP8 W_O scales")
        scale = scale.float()
        expected = tuple((s + b - 1) // b for s, b in zip(values.shape, block))
        if tuple(scale.shape) != expected:
            raise ValueError(f"unsupported packed FP8 W_O scale layout: {scale.shape}, expected {expected}")
        scale = scale.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)
        values = values * scale[:values.shape[0], :values.shape[1]]
    else:
        if not scale.is_floating_point():
            raise ValueError("unsupported packed FP8 W_O scales")
        # vLLM's per-tensor/channel FP8 kernels store W in [input, output].
        values = weight.float().t()
        if scale.numel() not in (1, values.shape[0]):
            raise ValueError(f"unsupported FP8 W_O scale shape: {scale.shape}")
        values = values * scale.float().reshape(-1, 1)
    expected = (projection.output_size_per_partition, projection.input_size_per_partition)
    if tuple(values.shape) != expected or not torch.isfinite(values).all():
        raise ValueError(f"invalid dequantized W_O: {values.shape}, expected {expected}")
    return values


def head_metrics(weight, kv_heads, head_dim):
    """Keep cross-query-head terms inside each shared KV head."""
    groups = weight.shape[1] // (kv_heads * head_dim)
    w = weight.reshape(weight.shape[0], kv_heads, groups, head_dim)
    return torch.einsum("ohgd,ohje->hgjde", w, w)


@torch.no_grad()
def sparse_loo(queries, keys, values, selected, positions, metric, n_ctx):
    """Return [KV head, row, context token] LOO and reconstructed head outputs.

    selected is the native request-relative token list, including the causal
    tail and -1 padding. The support stays fixed during each deletion. No
    retriever logits or output gate enter the label. Unselected tokens get zero.
    """
    rows, heads, dim = queries.shape
    tokens, kv_heads, _ = keys.shape
    assert values.shape == keys.shape and heads % kv_heads == 0
    assert selected.shape[0] == rows and positions.shape == (rows,)
    assert 0 < n_ctx <= tokens and torch.isfinite(queries).all()
    valid = selected >= 0
    if torch.any(selected < -1) or torch.any(selected[valid] >= tokens):
        raise ValueError("QSA selected an out-of-range token")
    if torch.any(valid & (selected > positions[:, None])):
        raise ValueError("QSA selected a future token")
    support = torch.zeros((rows, tokens + 1), device=queries.device, dtype=torch.bool)
    support.scatter_(1, torch.where(valid, selected, tokens).long(), True)
    support = support[:, :tokens]
    if torch.any(support.sum(1) < 2):
        raise ValueError("LOO requires at least two visible tokens")
    if not torch.equal(support.sum(1), valid.sum(1)):
        raise ValueError("duplicate QSA token indices")
    groups = heads // kv_heads
    dtype = metric.dtype
    q = queries.to(dtype).reshape(rows, kv_heads, groups, dim).permute(1, 2, 0, 3)
    k, v = keys.to(dtype).transpose(0, 1), values.to(dtype).transpose(0, 1)
    logits = torch.matmul(q, k[:, None].transpose(-2, -1)) * dim ** -0.5
    logits.masked_fill_(~support[None, None], -torch.inf)
    attention = logits.softmax(-1)
    output = torch.matmul(attention, v[:, None])
    a_ctx = attention[..., :n_ctx]
    coefficient = a_ctx / (1 - a_ctx).clamp_min(1e-6)
    influence = queries.new_empty((kv_heads, rows, n_ctx), dtype=dtype)
    for kv in range(kv_heads):
        vc, o, m = v[kv, :n_ctx], output[kv], metric[kv]
        # Same W_g^T W_h expansion as training/record_roll_qwen38.py.
        a = torch.einsum("nd,ghde,ne->ghn", vc, m, vc)
        b = torch.einsum("grd,ghde,ne->ghrn", o, m, vc)
        d = torch.einsum("grd,ghde,hre->ghr", o, m, o)
        term = a[:, :, None] - b - b.transpose(0, 1) + d[..., None]
        c = coefficient[kv]
        square = torch.einsum("grn,hrn,ghrn->rn", c, c, term)
        influence[kv] = square.clamp_min(0).sqrt()
    assert torch.isfinite(influence).all()
    return influence, output.permute(2, 0, 1, 3).reshape(rows, heads, dim)
