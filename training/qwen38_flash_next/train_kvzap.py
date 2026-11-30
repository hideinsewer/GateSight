#!/usr/bin/env python3
"""Train Qwen3.8-Flash-Next KVzap hidden-state MLPs on KVzip+ (label_s3) targets.

Faithfully reproduces NVIDIA/kvpress ``kvzap/train.py`` + ``kvzap/data.py`` on the
identical 2,428 Nemotron documents (500 sampled tokens/doc):
- Input: post-input_layernorm hidden states entering QSA self-attention (2560-d)
- Target: log(clamp(KVzip+, 1e-6)) with ungated KVzip+ = max_{j, h in group} A_{j,i}^{(h)} ||W_O^{(h)} v_i||_2 / ||h_j||_2
- Architecture: 12 per-layer Linear(2560 -> 512) -> GELU -> Linear(512 -> 2) MLPs
- Optimizer: AdamW (lr=5e-3, weight_decay=0.01), CosineAnnealingLR (15 epochs),
  batch_size=512, grad_clip=1.0, MSE loss, 5% validation monitoring split (seed=42).
"""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FULL_LAYERS = list(range(3, 48, 4))
NUM_LAYERS = len(FULL_LAYERS)
NUM_KV_HEADS = 2
NUM_QUERY_HEADS = 24
GQA_GROUPS = NUM_QUERY_HEADS // NUM_KV_HEADS
D_MODEL = 2560
DEFAULT_HIDDEN = 512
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
DEFAULT_MODEL = os.environ.get("KVC_MODEL", str(REPO / "models/Qwen3.8-Flash-Next-FP8"))
DEFAULT_OUT = REPO / "configs/qwen38_flash_next/kvzap_mlp.npz"


class KVzapLayerStack(nn.Module):
    """Batched 12-layer KVzap MLP stack: ``[B, L, D] -> [B, L, H_kv]``."""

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


@torch.no_grad()
def compute_kvzip_plus_s3(
    queries_rep,
    keys_sink,
    keys_ctx,
    keys_tail,
    values_ctx,
    hidden_rep,
    wo_r_factors,
    tile=128,
):
    """Exact ungated KVzip+ (Eq. 3 / label_s3) for one context + repeat pass.

    Parameters
    ----------
    queries_rep : [Q, 24, head_dim]
    keys_sink : [S, 2, head_dim]
    keys_ctx : [N, 2, head_dim]
    keys_tail : [M + Q, 2, head_dim]  (instruction/suffix tokens M followed by repeat tokens Q)
    values_ctx : [N, 2, head_dim]
    hidden_rep : [Q, d_model]
    wo_r_factors : [2, 12, head_dim, head_dim] upper-triangular QR factors of W_O^{(h)}
                   satisfying ||W_O^{(h)} v||_2 == ||R^{(h)} v||_2.

    Returns
    -------
    scores : [N, 2] float32 KVzip+ scores
    """
    q_len, q_heads, head_dim = queries_rep.shape
    n_ctx = keys_ctx.shape[0]
    sink = keys_sink.shape[0]
    tail_total = keys_tail.shape[0]
    prefix_tail = tail_total - q_len
    assert prefix_tail >= 0 and q_heads == NUM_QUERY_HEADS

    keys_all = torch.cat((keys_sink, keys_ctx, keys_tail), dim=0).permute(1, 0, 2).float()
    grouped_q = queries_rep.float().reshape(q_len, NUM_KV_HEADS, GQA_GROUPS, head_dim).permute(1, 2, 0, 3)
    inv_hnorm = hidden_rep.float().norm(dim=-1).clamp_min(1e-12).reciprocal()

    # ||W_O^{(kv, g)} v_{kv, i}||_2 via exact QR factor R^{(kv, g)}: [2, 12, N]
    v_ctx = values_ctx.float().permute(1, 0, 2)  # [2, N, head_dim]
    rv = torch.matmul(v_ctx[:, None], wo_r_factors.transpose(-1, -2))  # [2, 12, N, head_dim]
    wo_vnorm = rv.norm(dim=-1)  # [2, 12, N]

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

    scores = (max_scaled_attn * wo_vnorm).amax(dim=1).transpose(0, 1)  # [N, 2]
    return scores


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


def fit_kvzap_stack(
    X_cpu,
    Y_cpu,
    hidden=DEFAULT_HIDDEN,
    epochs=DEFAULT_EPOCHS,
    lr=DEFAULT_LR,
    batch_size=DEFAULT_BATCH,
    weight_decay=DEFAULT_WD,
    grad_clip=DEFAULT_CLIP,
    val_fraction=0.05,
    seed=0,
    val_seed=42,
    device="cuda",
):
    """Fit 12-layer KVzap MLP stack with 5% monitoring split, then return trained stack + curves."""
    n_rows, n_layers, d_in = X_cpu.shape
    n_kv = Y_cpu.shape[2]
    assert Y_cpu.shape == (n_rows, n_layers, n_kv)

    rng_val = np.random.default_rng(val_seed)
    perm_val = rng_val.permutation(n_rows)
    n_val = max(1, int(round(n_rows * val_fraction)))
    val_idx = np.sort(perm_val[:n_val])
    train_idx = np.sort(perm_val[n_val:])

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    dev = torch.device(device)
    model = KVzapLayerStack(n_layers=n_layers, d_in=d_in, hidden=hidden, d_out=n_kv).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = np.random.default_rng(seed)
    curves = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        order = train_idx[rng.permutation(len(train_idx))]
        train_loss_sum = 0.0
        train_count = 0
        for s in range(0, len(order), batch_size):
            b_idx = order[s : s + batch_size]
            xb = torch.as_tensor(X_cpu[b_idx], device=dev, dtype=torch.float32)
            yb = torch.as_tensor(Y_cpu[b_idx], device=dev, dtype=torch.float32)
            opt.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = F.mse_loss(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            train_loss_sum += float(loss.item()) * len(b_idx)
            train_count += len(b_idx)
        sched.step()

        model.eval()
        val_loss_sum = 0.0
        with torch.no_grad():
            for s in range(0, len(val_idx), batch_size):
                b_idx = val_idx[s : s + batch_size]
                xb = torch.as_tensor(X_cpu[b_idx], device=dev, dtype=torch.float32)
                yb = torch.as_tensor(Y_cpu[b_idx], device=dev, dtype=torch.float32)
                val_loss_sum += float(F.mse_loss(model(xb), yb).item()) * len(b_idx)
        row = {
            "epoch": ep,
            "lr": float(opt.param_groups[0]["lr"]),
            "train_mse": train_loss_sum / max(train_count, 1),
            "val_mse": val_loss_sum / max(len(val_idx), 1),
            "seconds": time.perf_counter() - t0,
        }
        curves.append(row)
        print(
            f"[KVzap epoch {ep:02d}/{epochs}] train_mse={row['train_mse']:.5f} "
            f"val_mse={row['val_mse']:.5f} lr={row['lr']:.6f} ({row['seconds']:.1f}s)",
            flush=True,
        )
    return model, curves


def export_kvzap_npz(path, model, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {"meta_json": np.asarray(json.dumps(meta, indent=2))}
    for fi, mod in enumerate(model.layers):
        lin1, _, lin2 = mod
        arrays[f"L{fi}__W1"] = lin1.weight.detach().cpu().float().numpy()
        arrays[f"L{fi}__b1"] = lin1.bias.detach().cpu().float().numpy()
        arrays[f"L{fi}__W2"] = lin2.weight.detach().cpu().float().numpy()
        arrays[f"L{fi}__b2"] = lin2.bias.detach().cpu().float().numpy()
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run_self_check():
    import tempfile

    sys_plugin = Path(__file__).resolve().parents[2] / "plugin" / "qwen38_flash_next"
    import sys
    if str(sys_plugin) not in sys.path:
        sys.path.insert(0, str(sys_plugin))
    from qwen38next_kvc.scorer import kvzap_chunk_scores

    torch.manual_seed(0)
    head_dim = 128
    w_full = torch.randn(D_MODEL, NUM_QUERY_HEADS * head_dim) * 0.02
    r_fac = wo_qr_factors(w_full)
    v = torch.randn(17, NUM_KV_HEADS, head_dim)
    w_reshaped = w_full.reshape(D_MODEL, NUM_KV_HEADS, GQA_GROUPS, head_dim)
    ref_norm = torch.einsum("ohgd,nhd->hgno", w_reshaped, v).norm(dim=-1)
    qr_norm = torch.matmul(v.permute(1, 0, 2)[:, None], r_fac.transpose(-1, -2)).norm(dim=-1)
    assert torch.allclose(ref_norm, qr_norm, rtol=1e-5, atol=1e-5)

    q_rep = torch.randn(9, NUM_QUERY_HEADS, head_dim)
    k_sink = torch.randn(4, NUM_KV_HEADS, head_dim)
    k_ctx = torch.randn(17, NUM_KV_HEADS, head_dim)
    k_tail = torch.randn(3 + 9, NUM_KV_HEADS, head_dim)
    h_rep = torch.randn(9, D_MODEL)
    s3 = compute_kvzip_plus_s3(q_rep, k_sink, k_ctx, k_tail, v, h_rep, r_fac, tile=4)
    assert s3.shape == (17, 2) and torch.all(s3 > 0) and torch.isfinite(s3).all()

    X = np.random.default_rng(0).standard_normal((64, NUM_LAYERS, D_MODEL)).astype(np.float16)
    Y = np.random.default_rng(1).standard_normal((64, NUM_LAYERS, NUM_KV_HEADS)).astype(np.float32)
    stack, curves = fit_kvzap_stack(X, Y, hidden=16, epochs=2, batch_size=16, device="cpu")
    assert len(curves) == 2
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "kvzap_mlp.npz"
        export_kvzap_npz(out, stack, {"arch": "kvzap_mlp", "full_layers": FULL_LAYERS})
        x_test = torch.as_tensor(X[:10, 3, :], dtype=torch.float32)
        expected = stack.layers[3](x_test).amax(dim=-1)
        actual = kvzap_chunk_scores(x_test, 3, path=str(out))
        assert torch.allclose(actual, expected, rtol=1e-5, atol=1e-6)
    print("FLASHNEXT_KVZAP_TRAINER_SELF_CHECK_OK")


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

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

    sys_plugin = Path(__file__).resolve().parents[2] / "plugin" / "qwen38_flash_next"
    import sys
    if str(sys_plugin) not in sys.path:
        sys.path.insert(0, str(sys_plugin))
    from qwen38next_kvc.loo import output_weight
    from vllm import LLM, SamplingParams
    from vllm.model_executor.models.qwen3_next import Qwen3NextAttention

    if args.docs.is_dir():
        doc_files = sorted(args.docs.glob("doc_*.json"))
        assert doc_files, f"no doc_*.json found in {args.docs}"
        docs = [json.loads(p.read_text(encoding="utf-8")) for p in doc_files]
    else:
        docs = json.loads(args.docs.read_text(encoding="utf-8"))
    if args.limit_docs > 0:
        docs = docs[: args.limit_docs]

    import atexit

    llm = LLM(
        model=args.model,
        dtype="bfloat16",
        tensor_parallel_size=1,
        max_model_len=6144,
        max_num_seqs=1,
        max_num_batched_tokens=6144,
        gpu_memory_utilization=float(os.environ.get("KVC_TRAIN_GPU_UTIL", "0.95")),
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_flashinfer_autotune=False,
        language_model_only=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=args.seed,
    )
    def _safe_shutdown(ec=llm.llm_engine.engine_core):
        try:
            ec.shutdown()
        except Exception:
            pass

    atexit.register(_safe_shutdown)
    tok = llm.get_tokenizer()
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

    runner = llm.llm_engine.model_executor.driver_worker.model_runner
    r_factors = {}
    attn_mods = {}
    for mod_name, mod in runner.model.named_modules():
        m = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn$", mod_name)
        if m is not None and int(m.group(1)) in FULL_LAYERS:
            fi = FULL_LAYERS.index(int(m.group(1)))
            r_factors[fi] = wo_qr_factors(output_weight(mod.o_proj))
            attn_mods[fi] = mod
    assert sorted(r_factors) == list(range(NUM_LAYERS))

    capture = {
        "active": False,
        "start_ctx": 0,
        "end_ctx": 0,
        "start_rep": 0,
        "end_rep": 0,
        "hidden_by_fi": {},
        "X": {},
        "S3": {},
    }
    attn_cls = type(attn_mods[0])
    orig_cls_forward = attn_cls.forward
    orig_project = Qwen3NextAttention._project_qkv_gate

    def _extract_hidden(f_args, f_kwargs):
        hidden = f_kwargs.get("hidden_states") if f_kwargs else None
        if hidden is None:
            tensors = [a for a in f_args if torch.is_tensor(a) and a.is_floating_point()]
            if tensors:
                hidden = tensors[0]
        return hidden

    def make_pre_hook(fi):
        def _pre(_mod, f_args, f_kwargs):
            if capture["active"]:
                hidden = _extract_hidden(f_args, f_kwargs)
                if hidden is not None:
                    capture["hidden_by_fi"][fi] = hidden

        return _pre

    def make_post_hook(fi):
        def _post(_mod, _f_args, _out):
            capture["hidden_by_fi"].pop(fi, None)

        return _post

    def hooked_cls_forward(self, *f_args, **f_kwargs):
        fi_cur = None
        if capture["active"]:
            layer_name = getattr(self, "layer_name", "")
            m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
            layer = int(m.group(1)) if m else None
            if layer in FULL_LAYERS:
                fi_cur = FULL_LAYERS.index(layer)
                if fi_cur not in capture["hidden_by_fi"]:
                    hidden = _extract_hidden(f_args, f_kwargs)
                    if hidden is not None:
                        capture["hidden_by_fi"][fi_cur] = hidden
        try:
            return orig_cls_forward(self, *f_args, **f_kwargs)
        finally:
            if fi_cur is not None:
                capture["hidden_by_fi"].pop(fi_cur, None)

    def hooked_project(self, *p_args, **p_kwargs):
        res = orig_project(self, *p_args, **p_kwargs)
        if not capture["active"]:
            return res
        layer_name = getattr(self, "layer_name", "")
        m = re.search(r"(?:^|\.)layers\.(\d+)(?:\.|$)", layer_name)
        layer = int(m.group(1)) if m else None
        if layer not in FULL_LAYERS:
            return res
        fi = FULL_LAYERS.index(layer)
        hidden = capture["hidden_by_fi"].get(fi)
        assert hidden is not None, f"missing post-layernorm hidden_states in {attn_cls.__name__}.forward (L{layer})"
        if hidden.dim() == 3 and hidden.shape[0] == 1:
            hidden = hidden[0]
        end_rep = capture["end_rep"]
        if hidden.shape[0] < end_rep:
            return res
        s_ctx, e_ctx = capture["start_ctx"], capture["end_ctx"]
        sink = min(N_SINK, s_ctx)
        q_all = res[0].reshape(hidden.shape[0], NUM_QUERY_HEADS, -1)
        k_all = res[1].reshape(hidden.shape[0], NUM_KV_HEADS, -1)
        v_all = res[2].reshape(hidden.shape[0], NUM_KV_HEADS, -1)
        s3 = compute_kvzip_plus_s3(
            q_all[e_ctx:end_rep],
            k_all[:sink],
            k_all[s_ctx:e_ctx],
            k_all[e_ctx:end_rep],
            v_all[s_ctx:e_ctx],
            hidden[e_ctx:end_rep],
            r_factors[fi],
        )
        capture["X"][fi] = hidden[s_ctx:e_ctx].detach().to(torch.float16).cpu().numpy()
        capture["S3"][fi] = s3.detach().cpu().numpy()
        return res

    hook_handles = []
    for fi, mod in attn_mods.items():
        hook_handles.append(mod.register_forward_pre_hook(make_pre_hook(fi), with_kwargs=True))
        hook_handles.append(mod.register_forward_hook(make_post_hook(fi)))
    attn_cls.forward = hooked_cls_forward
    Qwen3NextAttention._project_qkv_gate = hooked_project
    total_rows = len(docs) * args.tokens_per_doc
    d_model = None
    X_all = None
    Y_all = np.empty((total_rows, NUM_LAYERS, NUM_KV_HEADS), dtype=np.float32)

    t_collect = time.perf_counter()
    try:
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
            s_rep = e_ctx + len(repeat_q_ids) + len(suffix_ids)
            e_rep = s_rep + n_ctx
            capture.update(active=True, start_ctx=s_ctx, end_ctx=e_ctx, start_rep=s_rep, end_rep=e_rep, X={}, S3={})
            llm.generate(
                [{"prompt_token_ids": full_ids}],
                SamplingParams(temperature=0.0, max_tokens=1),
                use_tqdm=False,
            )
            capture["active"] = False
            assert sorted(capture["X"]) == list(range(NUM_LAYERS)), (
                f"doc {i}: chunked prefill split sequence of {len(full_ids)} tokens; increase max_num_batched_tokens"
            )
            if X_all is None:
                d_model = int(capture["X"][0].shape[1])
                X_all = np.empty((total_rows, NUM_LAYERS, d_model), dtype=np.float16)
            rng_doc = np.random.default_rng(args.seed + i)
            sel = np.sort(rng_doc.choice(n_ctx, size=args.tokens_per_doc, replace=False))
            lo, hi = i * args.tokens_per_doc, (i + 1) * args.tokens_per_doc
            for fi in range(NUM_LAYERS):
                X_all[lo:hi, fi] = capture["X"][fi][sel]
                Y_all[lo:hi, fi] = np.log(np.maximum(capture["S3"][fi][sel], TARGET_EPS))
            if (i + 1) % 100 == 0 or i + 1 == len(docs):
                print(f"[KVzap collect {i + 1}/{len(docs)}] elapsed={time.perf_counter() - t_collect:.1f}s", flush=True)
    finally:
        for h in hook_handles:
            h.remove()
        attn_cls.forward = orig_cls_forward
        Qwen3NextAttention._project_qkv_gate = orig_project
    del attn_mods

    import gc
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del r_factors, runner, llm
    gc.collect()
    torch.cuda.empty_cache()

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
        "d_model": int(d_model),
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
    print(f"SAVED Flash-Next KVzap scorer -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
