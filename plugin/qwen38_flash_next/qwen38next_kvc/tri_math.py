import torch


OFFSETS = tuple(1 << i for i in range(17))


def pair_components(x):
    assert x.shape[-1] == 256
    re = torch.cat((x[..., :32], x[..., 64:160]), dim=-1)
    im = torch.cat((x[..., 32:64], x[..., 160:256]), dim=-1)
    return re, im


def pre_rope_pair_components(queries, positions):
    """Undo text RoPE and return TriAttention's complex query components."""
    assert queries.ndim == 3 and queries.shape[1:] == (24, 256)
    if positions.ndim == 2:
        assert torch.all(positions == positions[:1]), "text MRoPE axes differ"
        positions = positions[0]
    assert positions.ndim == 1 and positions.numel() == queries.shape[0]
    bands = torch.arange(32, device=queries.device, dtype=torch.float64)
    omega = 1e7 ** (-2 * bands / 64)
    phase = positions.to(torch.float64)[:, None] * omega[None]
    cos = phase.cos().to(torch.float32)[:, None]
    sin = phase.sin().to(torch.float32)[:, None]
    rotated_real = queries[..., :32].float()
    rotated_imag = queries[..., 32:64].float()
    real = rotated_real * cos + rotated_imag * sin
    imag = -rotated_real * sin + rotated_imag * cos
    return (
        torch.cat((real, queries[..., 64:160].float()), dim=-1),
        torch.cat((imag, queries[..., 160:256].float()), dim=-1),
    )


def build_cs(round_start, device, dtype):
    bands = torch.arange(32, device=device, dtype=torch.float64)
    omega = torch.zeros(128, device=device, dtype=torch.float64)
    omega[:32] = 1e7 ** (-2 * bands / 64)
    times = round_start + torch.tensor(OFFSETS, device=device, dtype=torch.float64)
    phase = times[:, None] * omega[None]
    return phase.cos().mean(0).to(dtype), phase.sin().mean(0).to(dtype)


def build_weights(q_mean_real, q_mean_imag, q_abs_mean, round_start):
    expected = (24, 128)
    assert q_mean_real.shape == q_mean_imag.shape == q_abs_mean.shape == expected
    assert q_mean_real.device == q_mean_imag.device == q_abs_mean.device
    assert q_mean_real.dtype == q_mean_imag.dtype == q_abs_mean.dtype
    c, s = build_cs(round_start, q_mean_real.device, q_mean_real.dtype)
    w_re = q_mean_real * c - q_mean_imag * s
    w_im = q_mean_imag * c + q_mean_real * s
    w = q_mean_real.new_empty((24, 256))
    w[:, :32], w[:, 32:64] = w_re[:, :32], w_im[:, :32]
    w[:, 64:160], w[:, 160:256] = w_re[:, 32:], w_im[:, 32:]
    extra = q_abs_mean - torch.sqrt(q_mean_real.square() + q_mean_imag.square())
    return w, extra


def score_keys(
    keys,
    q_mean_real,
    q_mean_imag,
    q_abs_mean,
    round_start=None,
    bf16=True,
    return_heads=False,
):
    assert keys.ndim == 3 and keys.shape[2] == 256
    assert keys.shape[0] > 0
    kv_heads = keys.shape[1]
    query_heads = q_mean_real.shape[0]
    assert query_heads % kv_heads == 0
    groups = query_heads // kv_heads
    if round_start is None:
        round_start = keys.shape[0] - 1
    w, extra = build_weights(
        q_mean_real, q_mean_imag, q_abs_mean, round_start
    )
    if bf16:
        key_values = keys.to(torch.bfloat16)
        trig = torch.matmul(
            key_values.permute(1, 0, 2),
            w.reshape(kv_heads, groups, 256).permute(0, 2, 1).to(torch.bfloat16),
        ).float()
        key_re, key_im = pair_components(key_values.float())
    else:
        key_values = keys.to(w.dtype)
        trig = torch.matmul(
            key_values.permute(1, 0, 2),
            w.reshape(kv_heads, groups, 256).permute(0, 2, 1),
        )
        key_re, key_im = pair_components(key_values)
    key_abs = torch.sqrt(key_re.square() + key_im.square())
    mlr = torch.matmul(
        key_abs.permute(1, 0, 2),
        extra.reshape(kv_heads, groups, 128).permute(0, 2, 1),
    )
    heads = (trig + mlr).permute(1, 0, 2)
    # Native QSA uses one block list shared by all KV heads.
    return heads if return_heads else heads.amax(dim=(1, 2))
