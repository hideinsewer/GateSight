#!/usr/bin/env python3
"""Decoding-intensive long-CoT KV eviction evaluator for AIME 2024 / 2025 on Qwen3.8-27B.

Follows the FastKVzip / R-KV / TriAttention decoding-stage evaluation protocol:
- Dataset: AIME 2024 or AIME 2025 (30 problems each), pinned SHA-256 via ``extra_benchmarks``
- Generation: ``enable_thinking=True``, ``max_length=32768`` (forced answer suffix at
  ``max_length - offset`` with ``offset=2048``), ``temperature=0.6``, ``top_p=0.95``
- Periodic KV compaction every ``divide_length=128`` generated steps once cached tokens
  exceed ``kv_budget`` (e.g., 4096, 3072, 2048), leaving all 48 GDN recurrent states
  untouched while compacting the 16 full-attention KV caches per layer (dense ``[1, 4, K_l, 256]``
  tensors compatible with stock FlashAttention-2).
"""
import argparse
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PLUGIN_DIR = _REPO_ROOT / "plugin" / "qwen38_27b"
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from extra_benchmarks import ensure_aime24, ensure_aime25, load_aime
from paths import CONFIGS, DATA, MODELS, RESULTS, artifact_state, recorded, save_json
from scbench_metrics import SCORING_VERSION, score_one, score_summary

PROMPT_TEMPLATE = (
    "You are given a math problem.\n\nProblem: {question}\n\n "
    "You need to solve the problem step by step. First, you need to provide the "
    "chain-of-thought, then provide the final answer.\n\n "
    "Provide the final answer in the format: Final answer:  \\boxed{{}}"
)
PROMPT_FORCE_ANSWER = (
    "\n\nConsidering the limited time by the user, I have to give the solution "
    "based on the thinking directly now.\n</think>.\n\n"
)
FULL_LAYERS = tuple(range(3, 64, 4))
LINEAR_LAYERS = tuple(i for i in range(64) if i % 4 != 3)
METHODS = (
    "fullkv",
    "ours",
    "ours_flat",
    "kvzap",
    "triattention",
    "keydiff",
    "snapkv",
    "streamingllm",
)


def _bounded_vector_waterfill(target, weights, uppers):
    """Integer budgets ``0 <= k_i <= uppers[i]`` proportional to ``weights`` summing to ``target``."""
    import numpy as np

    w = np.asarray(weights, dtype=np.float64)
    u = np.asarray(uppers, dtype=np.int64)
    h = len(w)
    assert h == len(u) and h > 0
    assert np.all(w > 0) and np.all(np.isfinite(w)) and np.all(u >= 0)
    cap_sum = int(u.sum())
    if target >= cap_sum:
        return u.copy()
    if target <= 0:
        return np.zeros(h, dtype=np.int64)
    pos = u > 0
    pts = np.unique(np.concatenate([[0.0], u[pos] / w[pos]]))

    def clipped_sum(lam):
        return float(np.minimum(u.astype(np.float64), np.maximum(0.0, lam * w)).sum())

    totals = np.array([clipped_sum(p) for p in pts])
    j = int(np.searchsorted(totals, float(target)))
    assert 0 < j < len(pts), (target, totals)
    lo, hi = pts[j - 1], pts[j]
    mid = 0.5 * (lo + hi)
    active = (0.0 < mid * w) & (mid * w < u)
    assert active.any(), (target, lo, hi)
    fixed = clipped_sum(lo) - float((lo * w[active]).sum())
    lam = (float(target) - fixed) / float(w[active].sum())
    real = np.minimum(u.astype(np.float64), np.maximum(0.0, lam * w))
    k = np.empty(h, dtype=np.int64)
    at_lo = real <= 0.0
    at_hi = real >= u
    k[at_lo] = 0
    k[at_hi] = u[at_hi]
    free = ~(at_lo | at_hi)
    base = np.floor(real[free]).astype(np.int64)
    short = int(target) - int(k[~free].sum()) - int(base.sum())
    assert 0 <= short <= int(free.sum()), (short, int(free.sum()))
    frac = real[free] - base
    if short > 0:
        base[np.argsort(-frac, kind="stable")[:short]] += 1
    k[free] = base
    assert int(k.sum()) == int(target) and np.all((0 <= k) & (k <= u))
    return k


def allocate_decoding_layer_budgets(kv_budget, min_protected, gate_weights=None, cur_lengths=None):
    """Allocate per-layer token counts summing to ``min(sum(cur_lengths), 16 * kv_budget)``."""
    n_layers = len(FULL_LAYERS)
    if kv_budget < min_protected or min_protected < 1:
        raise ValueError(f"kv_budget ({kv_budget}) must be >= min_protected ({min_protected}) >= 1")
    if gate_weights is None:
        if cur_lengths is None:
            return [int(kv_budget)] * n_layers
        return [min(int(c), int(kv_budget)) for c in cur_lengths]
    weights = [float(w) for w in gate_weights]
    if len(weights) != n_layers or any(w <= 0 for w in weights):
        raise ValueError("gate_weights must be 16 positive layer weights")
    pool = n_layers * (kv_budget - min_protected)
    if cur_lengths is None:
        from kvc_plugin.scorer import _proportional_budget

        discretionary = _proportional_budget(pool, weights, pool, 0)
        budgets = [min_protected + int(x) for x in discretionary]
        assert sum(budgets) == n_layers * kv_budget
        return budgets
    assert len(cur_lengths) == n_layers
    protected = [min(int(c), min_protected) for c in cur_lengths]
    uppers = [max(0, int(c) - min_protected) for c in cur_lengths]
    target_total = min(sum(int(c) for c in cur_lengths), n_layers * int(kv_budget))
    target_disc = max(0, target_total - sum(protected))
    discretionary = _bounded_vector_waterfill(target_disc, weights, uppers)
    budgets = [int(p + d) for p, d in zip(protected, discretionary)]
    assert sum(budgets) == target_total
    return budgets


def allocate_decoding_global_score_budgets(mid_scores_layers, cur_lengths, kv_budget, min_protected):
    """Global top-B per-layer decoding allocation (adapting KVzap to per-layer capacities)."""
    import numpy as np

    n_layers = len(FULL_LAYERS)
    assert len(mid_scores_layers) == len(cur_lengths) == n_layers
    protected = [min(int(c), min_protected) for c in cur_lengths]
    uppers = np.asarray([max(0, int(c) - min_protected) for c in cur_lengths], dtype=np.int64)
    target_total = min(sum(int(c) for c in cur_lengths), n_layers * int(kv_budget))
    target_disc = max(0, target_total - sum(protected))
    if target_disc >= int(uppers.sum()):
        return [int(c) for c in cur_lengths]
    if target_disc <= 0:
        return protected
    flat_scores = []
    flat_layers = []
    for fi, arr in enumerate(mid_scores_layers):
        if arr.size:
            flat_scores.append(arr.reshape(-1))
            flat_layers.append(np.full(arr.size, fi, dtype=np.int64))
    all_scores = np.concatenate(flat_scores)
    all_layers = np.concatenate(flat_layers)
    B = 4 * target_disc
    if B >= all_scores.size:
        counts = uppers * 4
    else:
        top_idx = np.argpartition(-all_scores, B - 1)[:B]
        counts = np.bincount(all_layers[top_idx], minlength=n_layers)
    weights = np.maximum(counts.astype(np.float64), 1e-12)
    discretionary = _bounded_vector_waterfill(target_disc, weights, uppers)
    budgets = [int(p + d) for p, d in zip(protected, discretionary)]
    assert sum(budgets) == target_total
    return budgets


def select_layer_keep_indices(scores_lh, K_layer, first_tokens, window_size):
    """Select sorted kept positions of length ``K_layer`` per KV head.

    ``scores_lh`` has shape ``[seq_len, n_kv_heads]``. Positions ``[0 : first_tokens]``
    and ``[seq_len - window_size : seq_len]`` are unconditionally protected; remaining
    slots pick the highest-scoring middle positions per KV head.
    """
    import numpy as np

    seq_len, n_kv = scores_lh.shape
    if seq_len <= K_layer:
        base = np.arange(seq_len, dtype=np.int64)
        return np.stack([base] * n_kv, axis=0)
    first = min(first_tokens, K_layer)
    recent = min(window_size, K_layer - first)
    mid_budget = K_layer - first - recent
    mid_end = seq_len - recent
    prefix_idx = np.arange(first, dtype=np.int64)
    suffix_idx = np.arange(mid_end, seq_len, dtype=np.int64)
    kept = []
    for h in range(n_kv):
        if mid_budget > 0 and mid_end > first:
            mid_scores = scores_lh[first:mid_end, h]
            if len(mid_scores) <= mid_budget:
                mid_pick = np.arange(first, mid_end, dtype=np.int64)
            else:
                top_rel = np.argpartition(mid_scores, -mid_budget)[-mid_budget:]
                mid_pick = np.sort(first + top_rel.astype(np.int64))
            idx = np.concatenate([prefix_idx, mid_pick, suffix_idx])
        else:
            idx = np.concatenate([prefix_idx, suffix_idx])
        kept.append(idx)
    return np.stack(kept, axis=0)


def load_gate_layer_weights(gate_path):
    """Load the unified 16-layer all-24-query-head mean output-gate weights."""
    from kvc_plugin.scorer import kv_gate_scores

    return kv_gate_scores(str(gate_path)).mean(1).tolist()


def score_retained_tokens(feat_bank, cur_pos, fi, stacked_params, device="cuda"):
    """Score per-KV-head retained positions ``cur_pos`` (``[4, cur_len]``) using pure GDN features."""
    import torch
    import torch.nn.functional as F

    scorer_idx, scorer_valid, mu, sd, W1, b1, W2, b2 = stacked_params
    cur_len = int(cur_pos.shape[1])
    sc_heads = []
    for h in range(4):
        pos_t = torch.as_tensor(cur_pos[h], dtype=torch.long, device=device)
        raw_f = feat_bank[scorer_idx[fi]][:, pos_t].float()
        clamped_f = torch.stack(
            (
                raw_f[..., 0].clamp(0.0, 1.0),
                raw_f[..., 1].clamp(max=0.0),
                raw_f[..., 2].clamp(min=0.0),
            ),
            dim=-1,
        )
        win_feats = clamped_f * scorer_valid[fi].view(-1, 1, 1, 1)
        x_h = win_feats.permute(1, 0, 2, 3).reshape(cur_len, -1)
        xn_h = (x_h - mu[fi, h].unsqueeze(0)) / sd[fi, h].unsqueeze(0)
        hid_h = F.gelu(F.linear(xn_h, W1[fi, h], b1[fi, h]))
        sc_h = torch.sigmoid((hid_h * W2[fi, h].unsqueeze(0)).sum(-1) + b2[fi, h])
        sc_heads.append(sc_h)
    return torch.stack(sc_heads, dim=1).cpu().numpy()


def parse_args(argv=None):
    default_scorer = Path(os.environ.get("KVC_SCORER_PATH", str(CONFIGS / "qwen38_27b/mlp_scorers_umax.npz")))
    default_kvzap = Path(os.environ.get("KVC_KVZAP_PATH", str(CONFIGS / "qwen38_27b/kvzap_mlp.npz")))
    default_tri = Path(os.environ.get("KVC_TRI_STATS", str(CONFIGS / "qwen38_27b/tri_stats.npz")))
    default_gate = Path(os.environ.get("KVC_GATE_PATH", str(CONFIGS / "qwen38_27b/gate_heads.json")))
    parser = argparse.ArgumentParser(description="AIME 2024 / 2025 decoding-stage KV eviction evaluator")
    parser.add_argument("--task", choices=("aime24", "aime25"), default="aime24")
    parser.add_argument("--model", default=os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-27B")))
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--aime-file", type=Path, help="optional local JSONL override for AIME24/AIME25")
    parser.add_argument("--scorer", type=Path, default=default_scorer)
    parser.add_argument("--kvzap-scorer", type=Path, default=default_kvzap)
    parser.add_argument("--tri-stats", type=Path, default=default_tri)
    parser.add_argument("--gate-path", type=Path, default=default_gate)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=["fullkv", "ours", "triattention", "keydiff", "snapkv"])
    parser.add_argument("--kv-budgets", nargs="+", type=int, default=[4096, 3072, 2048])
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--offset", type=int, default=2048, help="reserved tokens for forced final answer after </think>")
    parser.add_argument("--divide-length", type=int, default=128, help="decoding step interval between KV compactions")
    parser.add_argument("--first-tokens", type=int, default=4)
    parser.add_argument("--window-size", type=int, default=128, help="local recent window for GateSight/KeyDiff/TriAttention")
    parser.add_argument("--snapkv-window-size", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--n-problems", type=int, default=0, help="0 = all 30 AIME problems")
    parser.add_argument("--start-problem", type=int, default=0, help="inclusive start problem index for sharding")
    parser.add_argument("--end-problem", type=int, default=0, help="exclusive end problem index for sharding (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup-kv-len", type=int, default=0, help="optional KV-length SDPA plan warmup before fullkv")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.out is None:
        args.out = RESULTS / "qwen38_27b" / f"{args.task}.json"
    return args


def _set_seed(seed):
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers.models.qwen3_5.modeling_qwen3_5 as Q
    from kvc_plugin.keydiff_math import score_keys as keydiff_score_keys
    from kvc_plugin.scorer import _stacked_params, kvzap_chunk_scores
    from kvc_plugin.tri_math import build_weights, pair_components
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    ensure_fn = ensure_aime25 if args.task == "aime25" else ensure_aime24
    aime_path = args.aime_file if args.aime_file else ensure_fn(args.data_dir)
    problems, digest = load_aime(aime_path, args.n_problems, task=args.task)
    if args.start_problem or args.end_problem:
        end_p = args.end_problem if args.end_problem > 0 else len(problems)
        problems = problems[args.start_problem:end_p]
    gate_weights = load_gate_layer_weights(args.gate_path)

    with np.load(args.tri_stats) as tri_npz:
        q_mean_real = torch.as_tensor(tri_npz["q_mean_real"], dtype=torch.float32, device="cuda")
        q_mean_imag = torch.as_tensor(tri_npz["q_mean_imag"], dtype=torch.float32, device="cuda")
        q_abs_mean = torch.as_tensor(tri_npz["q_abs_mean"], dtype=torch.float32, device="cuda")

    if "kvzap" in args.methods:
        assert args.kvzap_scorer.is_file(), (
            f"missing KVzap scorer {args.kvzap_scorer}; train it via training/qwen38_27b/train_kvzap.py"
        )
    config = {
        "task": args.task,
        "protocol": "fastkvzip-decoding-v1",
        "scoring_version": SCORING_VERSION,
        "model": recorded(args.model),
        "model_family": "27b",
        "artifacts": artifact_state(
            scorer=args.scorer,
            gate=args.gate_path,
            tri_stats=args.tri_stats,
            **({"kvzap": args.kvzap_scorer} if "kvzap" in args.methods else {}),
        ),
        "dataset_sha256": digest,
        "n_problems": len(problems),
        "methods": list(args.methods),
        "kv_budgets": list(args.kv_budgets),
        "max_length": args.max_length,
        "offset": args.offset,
        "divide_length": args.divide_length,
        "first_tokens": args.first_tokens,
        "window_size": args.window_size,
        "snapkv_window_size": args.snapkv_window_size,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "seed": args.seed,
    }
    if args.out.exists():
        if not args.resume:
            raise FileExistsError(f"{args.out} exists; pass --resume")
        payload = json.loads(args.out.read_text(encoding="utf-8"))
        ignore = ("methods", "scoring_version")
        stored = {k: v for k, v in payload.get("config", {}).items() if k not in ignore}
        mine = {k: v for k, v in config.items() if k not in ignore}
        if stored != mine:
            raise ValueError("resume configuration differs; use a new --out")
        payload["config"] = config
    else:
        payload = {"config": config, "rows": [], "summary": {}}
    done = {(r["context_index"], r["method"], r["budget"]) for r in payload["rows"]}

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa"
    )
    model.eval()
    lm = getattr(model.model, "language_model", model.model)
    think_end_ids = set(tokenizer.encode("</think>", add_special_tokens=False))
    force_ids = torch.tensor(
        [tokenizer.encode(PROMPT_FORCE_ANSWER, add_special_tokens=False)], dtype=torch.long, device="cuda"
    )

    # Hook GDN prefill and recurrent step kernels to record (beta, g, ||v||) online
    gdn_capture = {"active": False, "layer": None, "step_feats": {}}

    def make_gdn_pre_hook(lin_idx):
        def _hook(module, *_args, **_kwargs):
            gdn_capture["layer"] = lin_idx
        return _hook

    for lin_idx, layer_idx in enumerate(LINEAR_LAYERS):
        lm.layers[layer_idx].linear_attn.register_forward_pre_hook(make_gdn_pre_hook(lin_idx))

    for rule_name in (
        "torch_chunk_gated_delta_rule",
        "chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ):
        if hasattr(Q, rule_name) and getattr(Q, rule_name) is not None:
            orig_fn = getattr(Q, rule_name)

            def _wrap(fn):
                def _wrapped(query, key, value, g, beta, *r_args, **r_kwargs):
                    if gdn_capture["active"] and gdn_capture["layer"] is not None:
                        # value: [B, T, 48, 128] or [B, 48, T, 128] depending on kernel layout
                        if value.shape[2] == 48:
                            b_t, g_t, v_t = beta[0], g[0], value[0]
                        else:
                            b_t = beta[0].transpose(0, 1)
                            g_t = g[0].transpose(0, 1)
                            v_t = value[0].transpose(0, 1)
                        gdn_capture["step_feats"][gdn_capture["layer"]] = torch.stack(
                            (b_t.float(), g_t.float(), v_t.float().norm(dim=-1)), dim=-1
                        ).half()
                    return fn(query, key, value, g, beta, *r_args, **r_kwargs)
                return _wrapped

            setattr(Q, rule_name, _wrap(orig_fn))

    # Hook full-attention layers for SnapKV tail queries or online KVzap hidden-state scoring
    snap_queries = {}
    kvzap_bank = {}

    def make_attn_pre_hook(fi):
        def _hook(module, _args, kwargs):
            mode = gdn_capture.get("mode")
            if mode == "snapkv":
                hidden = kwargs["hidden_states"]
                q_len = hidden.shape[1]
                tail = hidden[:, -min(q_len, args.snapkv_window_size):, :]
                qg = module.q_proj(tail).view(1, tail.shape[1], 24, 512)
                q_raw, _ = torch.chunk(qg, 2, dim=-1)
                queries = module.q_norm(q_raw).transpose(1, 2)
                cos, sin = kwargs["position_embeddings"]
                cos_t, sin_t = cos[:, -tail.shape[1]:], sin[:, -tail.shape[1]:]
                q_rot = Q.apply_rotary_pos_emb(queries, queries, cos_t, sin_t)[0]
                prev = snap_queries.get(fi)
                merged = q_rot if prev is None else torch.cat([prev, q_rot], dim=2)
                snap_queries[fi] = merged[:, :, -args.snapkv_window_size:, :].detach()
            elif mode == "kvzap":
                hidden = kwargs["hidden_states"]
                sc = kvzap_chunk_scores(hidden[0], fi, path=str(args.kvzap_scorer)).transpose(0, 1).detach()
                prev = kvzap_bank.get(fi)
                kvzap_bank[fi] = sc if prev is None else torch.cat([prev, sc], dim=1)
        return _hook

    for fi, layer_idx in enumerate(FULL_LAYERS):
        lm.layers[layer_idx].self_attn.register_forward_pre_hook(make_attn_pre_hook(fi), with_kwargs=True)

    stacked_params = _stacked_params(str(args.scorer), "cuda", 0, 4) if any(m in ("ours", "ours_flat") for m in args.methods) else None

    @torch.no_grad()
    def compact_past_kv(past_kv, feat_bank, pos_per_layer, total_seen, method, kv_budget):
        win = args.snapkv_window_size if method == "snapkv" else args.window_size
        min_prot = args.first_tokens + win
        cur_lengths = [int(past_kv.layers[li].keys.shape[2]) for li in FULL_LAYERS]
        if method == "kvzap":
            mid_scores_layers = []
            for fi, cur_len in enumerate(cur_lengths):
                first = min(args.first_tokens, cur_len)
                mid_end = max(first, cur_len - win)
                mid_scores_layers.append(kvzap_bank[fi][:, first:mid_end].T.cpu().numpy())
            K_layers = allocate_decoding_global_score_budgets(
                mid_scores_layers, cur_lengths, kv_budget, min_prot
            )
        else:
            K_layers = allocate_decoding_layer_budgets(
                kv_budget,
                min_prot,
                gate_weights if method == "ours" else None,
                cur_lengths=cur_lengths,
            )
        for fi, li in enumerate(FULL_LAYERS):
            layer_cache = past_kv.layers[li]
            keys = layer_cache.keys  # [1, 4, L_cur, 256]
            values = layer_cache.values
            cur_len = keys.shape[2]
            K_l = K_layers[fi]
            if cur_len <= K_l:
                continue
            cur_pos = pos_per_layer[fi]  # [4, cur_len] int64 positions per KV head
            if method in ("ours", "ours_flat"):
                sc = score_retained_tokens(feat_bank, cur_pos, fi, stacked_params, device="cuda")
            elif method == "kvzap":
                assert kvzap_bank[fi].shape == (4, cur_len), (kvzap_bank[fi].shape, cur_len)
                sc = kvzap_bank[fi].T.cpu().numpy()
            elif method == "keydiff":
                k_l = keys[0].permute(1, 0, 2)  # [cur_len, 4, 256]
                sc = keydiff_score_keys(k_l).float().cpu().numpy()
            elif method == "triattention":
                k_l = keys[0].permute(1, 0, 2).to(torch.bfloat16)
                w, extra = build_weights(q_mean_real[fi], q_mean_imag[fi], q_abs_mean[fi], cur_len - 1)
                trig = torch.matmul(k_l.permute(1, 0, 2), w.reshape(4, 6, 256).permute(0, 2, 1).to(torch.bfloat16)).float()
                kr, ki = pair_components(k_l.float())
                ka = torch.sqrt(kr.square() + ki.square())
                mlr = torch.matmul(ka.permute(1, 0, 2), extra.reshape(4, 6, 128).permute(0, 2, 1))
                sc = (trig + mlr).permute(1, 0, 2).max(dim=-1).values.cpu().numpy()
            elif method == "snapkv":
                q_obs = snap_queries[fi].reshape(1, 4, 6, -1, 256)  # [1, 4, 6, W, 256]
                logits = torch.matmul(q_obs.float(), keys.unsqueeze(2).float().transpose(-1, -2)) / math.sqrt(256.0)
                probs = torch.softmax(logits, dim=-1).mean(dim=3)[0]  # [4, 6, cur_len]
                pooled = F.max_pool1d(probs.reshape(24, 1, cur_len), kernel_size=7, stride=1, padding=3).reshape(4, 6, cur_len)
                sc = pooled.mean(dim=1).T.cpu().numpy()
            elif method == "streamingllm":
                sc = np.zeros((cur_len, 4), dtype=np.float32)
            else:
                raise ValueError(f"Unsupported method {method}")

            keep_h = select_layer_keep_indices(sc, K_l, args.first_tokens, win)  # [4, K_l]
            # Gather per KV head so tensor remains dense [1, 4, K_l, 256]
            idx_t = torch.as_tensor(keep_h, dtype=torch.long, device=keys.device).unsqueeze(0).unsqueeze(-1)
            idx_exp = idx_t.expand(1, 4, K_l, 256)
            layer_cache.keys = torch.gather(keys, 2, idx_exp).contiguous()
            layer_cache.values = torch.gather(values, 2, idx_exp).contiguous()
            pos_per_layer[fi] = np.stack([cur_pos[h, keep_h[h]] for h in range(4)], axis=0)
            if method == "kvzap":
                idx_sc = torch.as_tensor(keep_h, dtype=torch.long, device=kvzap_bank[fi].device)
                kvzap_bank[fi] = torch.gather(kvzap_bank[fi], 1, idx_sc).contiguous()

    @torch.no_grad()
    def run_single_problem(problem, method, budget):
        _set_seed(args.seed + problem["index"])
        prompt_body = PROMPT_TEMPLATE.format(question=problem["question"])
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt_body}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to("cuda")
        prefill_len = int(input_ids.shape[1])
        max_think = args.max_length - args.offset

        gdn_capture["active"] = method in ("ours", "ours_flat")
        gdn_capture["mode"] = method
        gdn_capture["step_feats"].clear()
        snap_queries.clear()
        kvzap_bank.clear()

        started = time.perf_counter()
        out = model(input_ids=input_ids, use_cache=True, logits_to_keep=1)
        past_kv = out.past_key_values
        total_seen = prefill_len
        feat_chunks = []
        if gdn_capture["active"]:
            feat_chunks.append(torch.stack([gdn_capture["step_feats"][j] for j in range(48)], dim=0))
        pos_per_layer = [np.broadcast_to(np.arange(prefill_len, dtype=np.int64), (4, prefill_len)).copy() for _ in FULL_LAYERS]

        def sample_next(logits_last):
            probs = torch.softmax(logits_last.float() / max(args.temperature, 1e-5), dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = (cum - sorted_probs) > args.top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
            pick = torch.multinomial(sorted_probs, num_samples=1)
            return sorted_idx.gather(-1, pick)

        generated = []
        hit_think_end = False
        next_tok = sample_next(out.logits[:, -1, :])

        if method != "fullkv" and prefill_len > budget:
            feat_bank = torch.cat(feat_chunks, dim=1) if feat_chunks else None
            compact_past_kv(past_kv, feat_bank, pos_per_layer, total_seen, method, budget)

        while total_seen < args.max_length:
            tok_id = int(next_tok.item())
            generated.append(tok_id)
            if tok_id == tokenizer.eos_token_id:
                break
            if tok_id in think_end_ids:
                hit_think_end = True

            if not hit_think_end and total_seen >= max_think:
                # Feed forced-answer suffix token-by-token (q_len == 1) so SDPA keeps
                # attn_mask=None across heterogeneous per-layer KV cache lengths.
                for f_id in force_ids[0].tolist():
                    gdn_capture["step_feats"].clear()
                    f_tok = torch.tensor([[f_id]], dtype=torch.long, device="cuda")
                    pos_ids = torch.tensor([[total_seen]], dtype=torch.long, device="cuda")
                    out = model(
                        input_ids=f_tok,
                        past_key_values=past_kv,
                        position_ids=pos_ids,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    past_kv = out.past_key_values
                    if gdn_capture["active"]:
                        feat_chunks.append(torch.stack([gdn_capture["step_feats"][j] for j in range(48)], dim=0))
                    step_col = np.full((4, 1), total_seen, dtype=np.int64)
                    for fi in range(16):
                        pos_per_layer[fi] = np.concatenate([pos_per_layer[fi], step_col], axis=1)
                    total_seen += 1
                    generated.append(f_id)
                hit_think_end = True
                next_tok = sample_next(out.logits[:, -1, :])
                continue

            gdn_capture["step_feats"].clear()
            pos_ids = torch.tensor([[total_seen]], dtype=torch.long, device="cuda")
            out = model(
                input_ids=next_tok,
                past_key_values=past_kv,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            past_kv = out.past_key_values
            if gdn_capture["active"]:
                feat_chunks.append(torch.stack([gdn_capture["step_feats"][j] for j in range(48)], dim=0))
            step_col = np.full((4, 1), total_seen, dtype=np.int64)
            for fi in range(16):
                pos_per_layer[fi] = np.concatenate([pos_per_layer[fi], step_col], axis=1)
            total_seen += 1
            next_tok = sample_next(out.logits[:, -1, :])

            if method != "fullkv" and (total_seen - prefill_len) % args.divide_length == 0:
                total_cached = sum(int(past_kv.layers[li].keys.shape[2]) for li in FULL_LAYERS)
                if total_cached > len(FULL_LAYERS) * budget:
                    feat_bank = torch.cat(feat_chunks, dim=1) if feat_chunks else None
                    compact_past_kv(past_kv, feat_bank, pos_per_layer, total_seen, method, budget)

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        text = tokenizer.decode(generated, skip_special_tokens=True)
        return text, prefill_len, len(generated), elapsed

    def save_payload():
        args.out.parent.mkdir(parents=True, exist_ok=True)
        grouped = {}
        for row in payload["rows"]:
            key_name = "no_prune" if row["method"] == "no_prune" else f"{row['method']}@{row['budget']}"
            grouped.setdefault(key_name, []).append(row)
        payload["summary"] = {
            name: {**score_summary(vals, args.task), "n": len(vals),
                   "mean_generated_tokens": statistics.fmean(v["generated_tokens"] for v in vals),
                   "mean_seconds": statistics.fmean(v["seconds"] for v in vals)}
            for name, vals in sorted(grouped.items())
        }
        save_json(args.out, payload)

    @torch.no_grad()
    def warmup_kv_cache(target_len):
        if target_len <= 16:
            return
        gdn_capture["active"] = False
        gdn_capture["mode"] = "fullkv"
        gdn_capture["step_feats"].clear()
        snap_queries.clear()
        kvzap_bank.clear()
        t_w0 = time.perf_counter()
        w_ids = torch.ones((1, 16), dtype=torch.long, device="cuda")
        out_w = model(input_ids=w_ids, use_cache=True, logits_to_keep=1)
        past_w = out_w.past_key_values
        step_tok = torch.ones((1, 1), dtype=torch.long, device="cuda")
        for cur_t in range(16, target_len):
            pos_ids = torch.tensor([[cur_t]], dtype=torch.long, device="cuda")
            out_w = model(
                input_ids=step_tok,
                past_key_values=past_w,
                position_ids=pos_ids,
                use_cache=True,
                logits_to_keep=1,
            )
            past_w = out_w.past_key_values
            if (cur_t + 1) % 2048 == 0 or (cur_t + 1) == target_len:
                torch.cuda.synchronize()
                print(f"[warmup] kv_len={cur_t + 1}/{target_len} elapsed={time.perf_counter() - t_w0:.1f}s", flush=True)
        del out_w, past_w
        torch.cuda.empty_cache()

    runs = []
    for method in args.methods:
        if method == "fullkv":
            runs.append(("no_prune", 1.0, "fullkv"))
        else:
            for b in args.kv_budgets:
                runs.append((method, int(b), method))

    need_fullkv = any(
        exec_m == "fullkv" and (prob["index"], out_m, b_val) not in done
        for out_m, b_val, exec_m in runs
        for prob in problems
    )
    pending_compacted = sum(
        1
        for out_m, b_val, exec_m in runs
        if exec_m != "fullkv"
        for prob in problems
        if (prob["index"], out_m, b_val) not in done
    )
    warmup_after = pending_compacted // 2 if pending_compacted > 0 else 0
    compacted_done_now = 0
    warmed_up = False

    for out_method, budget_val, exec_method in runs:
        for prob in problems:
            row_id = (prob["index"], out_method, budget_val)
            if row_id in done:
                continue
            if (
                args.warmup_kv_len > 0
                and need_fullkv
                and not warmed_up
                and (exec_method == "fullkv" or (warmup_after > 0 and compacted_done_now >= warmup_after))
            ):
                warmup_kv_cache(args.warmup_kv_len)
                warmed_up = True
            pred, prefill_n, gen_n, sec = run_single_problem(prob, exec_method, int(budget_val))
            sc = score_one(pred, prob["label"], args.task)
            payload["rows"].append({
                "context_index": prob["index"],
                "context_id": prob["id"],
                "query_index": 0,
                "method": out_method,
                "budget": budget_val,
                "prefill_tokens": prefill_n,
                "generated_tokens": gen_n,
                "prediction": pred,
                "ground_truth": prob["label"],
                "score": sc,
                "seconds": sec,
            })
            done.add(row_id)
            if exec_method != "fullkv":
                compacted_done_now += 1
            save_payload()
            print(f"[{args.task}] {out_method}@{budget_val} idx={prob['index']} score={sc} gen={gen_n} {sec:.1f}s", flush=True)


if __name__ == "__main__":
    main()
