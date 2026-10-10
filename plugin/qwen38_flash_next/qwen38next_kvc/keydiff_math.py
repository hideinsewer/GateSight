def layer_scores(keys):
    assert keys.ndim == 3 and keys.shape[0] > 0 and keys.shape[1:] == (2, 256)
    values = keys.float()
    anchor = values.mean(dim=0, keepdim=True)
    cosine = (values * anchor).sum(dim=-1) / (
        values.norm(dim=-1) * anchor.norm(dim=-1) + 1e-6
    )
    return (-cosine).amax(dim=1)
