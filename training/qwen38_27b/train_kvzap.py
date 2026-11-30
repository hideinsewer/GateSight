#!/usr/bin/env python3
"""Train Qwen3.8-27B KVzap hidden-state MLPs on KVzip+ (label_s3) targets.

Faithfully reproduces NVIDIA/kvpress ``kvzap/train.py`` + ``kvzap/data.py`` on the
identical 2,428 Nemotron documents (500 sampled tokens/doc):
- Input: post-input_layernorm hidden states entering full self-attention (5120-d)
- Target: log(clamp(KVzip+, 1e-6)) with ungated KVzip+ = max_{j, h in group} A_{j,i}^{(h)} ||W_O^{(h)} v_i||_2 / ||h_j||_2
- Architecture: 16 per-layer Linear(5120 -> 640) -> GELU -> Linear(640 -> 4) MLPs
- Optimizer: AdamW (lr=5e-3, weight_decay=0.01), CosineAnnealingLR (15 epochs),
  batch_size=512, grad_clip=1.0, MSE loss, 5% validation monitoring split (seed=42).
"""

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FULL_LAYERS = list(range(3, 64, 4))
NUM_LAYERS = len(FULL_LAYERS)
NUM_KV_HEADS = 4
NUM_QUERY_HEADS = 24
GQA_GROUPS = NUM_QUERY_HEADS // NUM_KV_HEADS
HEAD_DIM = 256
D_MODEL = 5120
DEFAULT_HIDDEN = 640
DEFAULT_EPOCHS = 15
DEFAULT_LR = 5e-3
DEFAULT_BATCH = 512
DEFAULT_WD = 0.01
DEFAULT_CLIP = 1.0
TARGET_EPS = 1e-6
N_SINK = 4
PROMPT_REPEAT = "\n\nRepeat the previous context exactly."

REPO = Path(__file__).resolve().parents[2]
DEFAULT_DOCS = REPO / "data/corpus/nemotron_docs.json"
DEFAULT_MODEL = os.environ.get("KVC_MODEL", str(REPO / "models/Qwen3.8-27B"))
DEFAULT_OUT = REPO / "configs/qwen38_27b/kvzap_mlp.npz"


class KVzapLayerStack(nn.Module):
    """Batched 16-layer KVzap MLP stack: ``[B, L, D] -> [B, L, H_kv]``."""

    def __init__(self, n_layers=NUM_LAYERS, d_in=D_MODEL, hidden=DEFAULT_HIDDEN, d_out=NUM_KV_HEADS):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d_in, hidden),
                nn.GELU(),
                nn.Linear(hidden, d_out),
            )
            for _ in range(n_layers)
        )

    def forward(self, x):
        return torch.stack([mod(x[:, i, :]) for i, mod in enumerate(self.layers)], dim=1)


def wo_qr_factors(weight, kv_heads=NUM_KV_HEADS, q_heads=NUM_QUERY_HEADS):
    """Precompute per-query-head QR upper-triangular factors R so ||W_O^{(h)} v||_2 == ||R^{(h)} v||_2."""
    groups = q_heads // kv_heads
    head_dim = weight.shape[1] // q_heads
    w = weight.float().reshape(weight.shape[0], kv_heads, groups, head_dim)
    factors = torch.empty((kv_heads, groups, head_dim, head_dim), dtype=torch.float32, device=weight.device)
    for kv in range(kv_heads):
        for g in range(groups):
            _, r = torch.linalg.qr(w[:, kv, g, :], mode="reduced")
            factors[kv, g] = r
    return factors


@torch.no_grad()
def compute_kvzip_plus_s3(
    queries_rep,
    keys_sink,
    keys_ctx,
    keys_tail,
    values_ctx,
    hidden_rep,
    wo_r_factors,
    tile=64,
):
    """Compute exact ungated KVzip+ (``label_s3``) scores ``[N, 4]`` for one context."""
    q_len, q_heads, head_dim = queries_rep.shape
    n_ctx = keys_ctx.shape[0]
    sink = keys_sink.shape[0]
    tail_total = keys_tail.shape[0]
    prefix_tail = tail_total - q_len
    assert prefix_tail >= 0 and q_heads == NUM_QUERY_HEADS

    keys_all = torch.cat((keys_sink, keys_ctx, keys_tail), dim=0).permute(1, 0, 2).float()
    grouped_q = queries_rep.float().reshape(q_len, NUM_KV_HEADS, GQA_GROUPS, head_dim).permute(1, 2, 0, 3)
    inv_hnorm = hidden_rep.float().norm(dim=-1).clamp_min(1e-12).reciprocal()

    v_ctx = values_ctx.float().permute(1, 0, 2)  # [4, N, head_dim]
    rv = torch.matmul(v_ctx[:, None], wo_r_factors.transpose(-1, -2))  # [4, 6, N, head_dim]
    wo_vnorm = rv.norm(dim=-1)  # [4, 6, N]

    max_scaled_attn = torch.zeros(
        (NUM_KV_HEADS, GQA_GROUPS, n_ctx), dtype=torch.float32, device=queries_rep.device
    )
    own_base = sink + n_ctx + prefix_tail
    scale = head_dim ** -0.5
    for lo in range(0, q_len, tile):
        hi = min(q_len, lo + tile)
        width = hi - lo
        k_end = own_base + hi
        logits = torch.matmul(
            grouped_q[:, :, lo:hi], keys_all[:, None, :k_end].transpose(-2, -1)
        ) * scale
        causal = torch.ones((width, width), dtype=torch.bool, device=queries_rep.device).triu(1)
        logits[..., own_base + lo : k_end].masked_fill_(causal[None, None], -torch.inf)
        probs_ctx = torch.softmax(logits, dim=-1)[..., sink : sink + n_ctx]
        weighted = probs_ctx * inv_hnorm[None, None, lo:hi, None]
        max_scaled_attn = torch.maximum(max_scaled_attn, weighted.amax(dim=2))

    return (max_scaled_attn * wo_vnorm).amax(dim=1).transpose(0, 1)


def fit_kvzap_stack(
    X_cpu,
    Y_cpu,
    hidden=DEFAULT_HIDDEN,
    epochs=DEFAULT_EPOCHS,
    lr=DEFAULT_LR,
    batch_size=DEFAULT_BATCH,
    weight_decay=DEFAULT_WD,
    grad_clip=DEFAULT_CLIP,
    seed=0,
    val_frac=0.05,
    device="cuda",
):
    """Train all 16 KVzap MLPs with KVzap's official schedule."""
    n_rows, n_layers, d_in = X_cpu.shape
    _, n_layers_y, d_out = Y_cpu.shape
    assert n_layers == n_layers_y

    perm = np.random.default_rng(42).permutation(n_rows)
    n_val = max(1, int(round(val_frac * n_rows)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    torch.manual_seed(seed)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = KVzapLayerStack(n_layers=n_layers, d_in=d_in, hidden=hidden, d_out=d_out).to(device=device, dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_t = torch.from_numpy(X_cpu) if isinstance(X_cpu, np.ndarray) else X_cpu
    Y_t = torch.from_numpy(Y_cpu) if isinstance(Y_cpu, np.ndarray) else Y_cpu
    curves = []
    rng = np.random.default_rng(seed + 100)

    for epoch in range(epochs):
        t0 = time.perf_counter()
        model.train()
        order = train_idx[rng.permutation(len(train_idx))]
        train_loss_sum = 0.0
        train_count = 0
        for b0 in range(0, len(order), batch_size):
            sel = torch.as_tensor(order[b0 : b0 + batch_size], dtype=torch.long)
            xb = X_t.index_select(0, sel).to(device=device, dtype=torch.float32, non_blocking=True)
            yb = Y_t.index_select(0, sel).to(device=device, dtype=torch.float32, non_blocking=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            train_loss_sum += float(loss.detach().item()) * len(sel)
            train_count += len(sel)
        sched.step()

        model.eval()
        val_loss_sum = 0.0
        val_ss_tot = 0.0
        with torch.no_grad():
            y_val_mean = Y_t.index_select(0, torch.as_tensor(val_idx, dtype=torch.long)).float().mean(dim=0, keepdim=True).to(device)
            for b0 in range(0, len(val_idx), batch_size):
                sel = torch.as_tensor(val_idx[b0 : b0 + batch_size], dtype=torch.long)
                xb = X_t.index_select(0, sel).to(device=device, dtype=torch.float32, non_blocking=True)
                yb = Y_t.index_select(0, sel).to(device=device, dtype=torch.float32, non_blocking=True)
                pred = model(xb)
                val_loss_sum += float(F.mse_loss(pred, yb, reduction="sum").item())
                val_ss_tot += float(((yb - y_val_mean).square()).sum().item())
        val_mse = val_loss_sum / (len(val_idx) * n_layers * d_out)
        val_r2 = 1.0 - (val_loss_sum / max(val_ss_tot, 1e-12))
        row = {
            "epoch": epoch + 1,
            "train_mse": train_loss_sum / max(train_count, 1),
            "val_mse": val_mse,
            "val_r2": val_r2,
            "lr": float(opt.param_groups[0]["lr"]),
            "seconds": time.perf_counter() - t0,
        }
        curves.append(row)
        print(
            f"[KVzap-27B epoch {epoch + 1:02d}/{epochs}] "
            f"train_mse={row['train_mse']:.5f} val_mse={val_mse:.5f} val_r2={val_r2:.4f} ({row['seconds']:.1f}s)",
            flush=True,
        )
    return model, curves


def export_kvzap_npz(out_path, model, meta):
    """Export per-layer ``L{fi}__{W1,b1,W2,b2}`` NPZ consumed by ``kvc_plugin.scorer``."""
    arrays = {"meta_json": np.asarray(json.dumps(meta))}
    state = model.cpu().state_dict()
    for fi in range(len(model.layers)):
        arrays[f"L{fi}__W1"] = state[f"layers.{fi}.0.weight"].numpy().astype(np.float32, copy=True)
        arrays[f"L{fi}__b1"] = state[f"layers.{fi}.0.bias"].numpy().astype(np.float32, copy=True)
        arrays[f"L{fi}__W2"] = state[f"layers.{fi}.2.weight"].numpy().astype(np.float32, copy=True)
        arrays[f"L{fi}__b2"] = state[f"layers.{fi}.2.bias"].numpy().astype(np.float32, copy=True)
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **arrays)


def run_self_check():
    """Verify QR norm identity, label_s3 formula, and NPZ export compatibility with kvc_plugin."""
    import sys
    import tempfile

    sys_plugin = REPO / "plugin" / "qwen38_27b"
    if str(sys_plugin) not in sys.path:
        sys.path.insert(0, str(sys_plugin))
    from kvc_plugin.scorer import kvzap_chunk_scores

    torch.manual_seed(0)
    head_dim = 16
    d_small = 64
    w_full = torch.randn(d_small, NUM_QUERY_HEADS * head_dim)
    r_fac = wo_qr_factors(w_full, kv_heads=NUM_KV_HEADS, q_heads=NUM_QUERY_HEADS)
    v = torch.randn(17, NUM_KV_HEADS, head_dim)
    w_reshaped = w_full.reshape(d_small, NUM_KV_HEADS, GQA_GROUPS, head_dim)
    ref_norm = torch.einsum("ohgd,nhd->hgno", w_reshaped, v).norm(dim=-1)
    qr_norm = torch.matmul(v.permute(1, 0, 2)[:, None], r_fac.transpose(-1, -2)).norm(dim=-1)
    assert torch.allclose(ref_norm, qr_norm, rtol=1e-5, atol=1e-5)

    q_rep = torch.randn(12, NUM_QUERY_HEADS, head_dim)
    k_sink = torch.randn(4, NUM_KV_HEADS, head_dim)
    k_ctx = torch.randn(17, NUM_KV_HEADS, head_dim)
    k_tail = torch.randn(12, NUM_KV_HEADS, head_dim)
    h_rep = torch.randn(12, d_small)
    s3 = compute_kvzip_plus_s3(q_rep, k_sink, k_ctx, k_tail, v, h_rep, r_fac, tile=5)
    assert s3.shape == (17, 4) and torch.all(s3 > 0) and torch.isfinite(s3).all()

    X = np.random.default_rng(0).standard_normal((64, NUM_LAYERS, D_MODEL)).astype(np.float16)
    Y = np.random.default_rng(1).standard_normal((64, NUM_LAYERS, NUM_KV_HEADS)).astype(np.float32)
    stack, curves = fit_kvzap_stack(X, Y, hidden=16, epochs=2, batch_size=16, device="cpu")
    assert len(curves) == 2
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "kvzap_mlp.npz"
        export_kvzap_npz(out, stack, {"arch": "kvzap_mlp", "full_layers": FULL_LAYERS})
        x_test = torch.as_tensor(X[:10, 3, :], dtype=torch.float32)
        expected = stack.layers[3](x_test)
        actual = kvzap_chunk_scores(x_test, 3, path=str(out))
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
    print("27B_KVZAP_TRAINER_SELF_CHECK_OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS)
    parser.add_argument("--out", type=Path, required=False, default=DEFAULT_OUT)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--tokens-per-doc", type=int, default=500)
    parser.add_argument("--limit-docs", type=int, default=0)
    parser.add_argument("--hidden", type=int, default=DEFAULT_HIDDEN)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()

    if args.self_check:
        run_self_check()
        return

    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    if args.docs.is_dir():
        doc_files = sorted(args.docs.glob("doc_*.json"))
        assert doc_files, f"no doc_*.json found in {args.docs}"
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in doc_files]
    else:
        docs = json.loads(args.docs.read_text(encoding="utf-8"))
    if args.limit_docs > 0:
        docs = docs[: args.limit_docs]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    dummy = "__KVZAP_CHAT_SPLIT_9F3A__"
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": dummy}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    prefix_str, suffix_str = rendered.split(dummy)
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False)
    suffix_ids = tok.encode(suffix_str, add_special_tokens=False)
    repeat_q_ids = tok.encode(PROMPT_REPEAT, add_special_tokens=False)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()
    lm = getattr(model.model, "language_model", model.model)

    r_factors = {}
    for fi, li in enumerate(FULL_LAYERS):
        mod = lm.layers[li].self_attn
        r_factors[fi] = wo_qr_factors(mod.o_proj.weight.detach())

    capture = {"active": False, "start_ctx": 0, "end_ctx": 0, "end_rep": 0, "X": {}, "S3": {}}

    def make_hook(fi, li):
        def _hook(module, _h_args, kwargs, _output):
            if not capture["active"]:
                return
            hidden = kwargs["hidden_states"]  # [1, T, 5120]
            cache = kwargs["past_key_values"]
            s_ctx, e_ctx, e_rep = capture["start_ctx"], capture["end_ctx"], capture["end_rep"]
            sink = min(N_SINK, s_ctx)
            qg = module.q_proj(hidden).view(1, hidden.shape[1], NUM_QUERY_HEADS, HEAD_DIM * 2)
            q_raw, _ = torch.chunk(qg, 2, dim=-1)
            queries = module.q_norm(q_raw).transpose(1, 2)
            cos, sin = kwargs["position_embeddings"]
            q_rot = Q.apply_rotary_pos_emb(queries, queries, cos, sin)[0][0].transpose(0, 1)  # [T, 24, 256]
            layer_cache = cache.layers[li]
            k_all = layer_cache.keys[0].transpose(0, 1)    # [T, 4, 256]
            v_all = layer_cache.values[0].transpose(0, 1)  # [T, 4, 256]
            h0 = hidden[0]
            s3 = compute_kvzip_plus_s3(
                q_rot[e_ctx:e_rep],
                k_all[:sink],
                k_all[s_ctx:e_ctx],
                k_all[e_ctx:e_rep],
                v_all[s_ctx:e_ctx],
                h0[e_ctx:e_rep],
                r_factors[fi],
            )
            capture["X"][fi] = h0[s_ctx:e_ctx].detach().to(torch.float16).cpu().numpy()
            capture["S3"][fi] = s3.detach().cpu().numpy()

        return _hook

    handles = [
        lm.layers[li].self_attn.register_forward_hook(make_hook(fi, li), with_kwargs=True)
        for fi, li in enumerate(FULL_LAYERS)
    ]

    total_rows = len(docs) * args.tokens_per_doc
    X_all = np.empty((total_rows, NUM_LAYERS, D_MODEL), dtype=np.float16)
    Y_all = np.empty((total_rows, NUM_LAYERS, NUM_KV_HEADS), dtype=np.float32)

    t_collect = time.perf_counter()
    try:
        with torch.no_grad():
            for i, doc in enumerate(docs):
                if "context_ids" in doc:
                    c_full = list(doc["context_ids"])
                    assert c_full[: len(prefix_ids)] == prefix_ids, (i, c_full[: len(prefix_ids)], prefix_ids)
                    ctx_ids = c_full[len(prefix_ids) :][-2048:]
                else:
                    ctx_ids = tok.encode(doc["ctx"], add_special_tokens=False)[-2048:]
                n_ctx = len(ctx_ids)
                assert n_ctx >= args.tokens_per_doc, f"doc {i} length {n_ctx} < {args.tokens_per_doc}"
                full_ids = prefix_ids + ctx_ids + repeat_q_ids + suffix_ids + ctx_ids
                s_ctx = len(prefix_ids)
                e_ctx = s_ctx + n_ctx
                e_rep = len(full_ids)
                capture.update(active=True, start_ctx=s_ctx, end_ctx=e_ctx, end_rep=e_rep, X={}, S3={})
                inp = torch.tensor([full_ids], dtype=torch.long, device="cuda")
                out = lm(input_ids=inp, use_cache=True)
                del out, inp
                capture["active"] = False
                assert sorted(capture["X"]) == list(range(NUM_LAYERS))
                rng_doc = np.random.default_rng(args.seed + i)
                sel = np.sort(rng_doc.choice(n_ctx, size=args.tokens_per_doc, replace=False))
                lo, hi = i * args.tokens_per_doc, (i + 1) * args.tokens_per_doc
                for fi in range(NUM_LAYERS):
                    X_all[lo:hi, fi] = capture["X"][fi][sel]
                    Y_all[lo:hi, fi] = np.log(np.maximum(capture["S3"][fi][sel], TARGET_EPS))
                if (i + 1) % 100 == 0 or i + 1 == len(docs):
                    print(f"[KVzap-27B collect {i + 1}/{len(docs)}] elapsed={time.perf_counter() - t_collect:.1f}s", flush=True)
    finally:
        for h in handles:
            h.remove()

    collect_seconds = time.perf_counter() - t_collect
    stack, curves = fit_kvzap_stack(
        X_all,
        Y_all,
        hidden=args.hidden,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        device="cuda",
    )
    meta = {
        "arch": "kvzap_mlp",
        "model": args.model,
        "full_layers": FULL_LAYERS,
        "d_model": D_MODEL,
        "hidden": args.hidden,
        "n_kv_heads": NUM_KV_HEADS,
        "docs_used": len(docs),
        "tokens_per_doc": args.tokens_per_doc,
        "rows": int(total_rows),
        "target": "log(clamp(label_s3, 1e-6))",
        "loss": "mse",
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": DEFAULT_WD,
        "gradient_clip_norm": DEFAULT_CLIP,
        "collect_seconds": collect_seconds,
        "curves": curves,
    }
    export_kvzap_npz(args.out, stack, meta)
    if args.report:
        Path(args.report).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"SAVED 27B KVzap scorer -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
