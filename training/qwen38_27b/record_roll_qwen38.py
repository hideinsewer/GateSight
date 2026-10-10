#!/usr/bin/env python3
"""Record free GDN features and joint-KV influence labels from self rollouts."""

import argparse
import json
import math
import os
import subprocess
import time

import numpy as np
import torch
import torch.nn.functional as F
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
N_HEADS = 24
N_KV = 4
N_GROUPS = 6
HEAD_DIM = 256
HIDDEN_SIZE = 5120
FEATURE_COLUMNS = ["beta", "g", "vnorm"]
SCORE_DEFINITION = (
    "For each full-attention layer, KV head, rollout row r, and context entry i: jointly remove "
    "entry i from all six sharing query heads, sum their exact leave-one-out changes after their "
    "W_O slices, and take the L2 norm. The label is the plain mean over every token of every "
    "rollout, max-normalised over context positions per layer and KV head; no attention gate, "
    "discount, or lambda is used."
)


class Recorder:
    def __init__(self, full_layers, linear_layers, metrics, prefix_length, suffix_length):
        self.full_layers = full_layers
        self.linear_layers = linear_layers
        self.full_index = {layer: i for i, layer in enumerate(full_layers)}
        self.metrics = metrics
        self.prefix_length = prefix_length
        self.suffix_length = suffix_length
        self.rng = np.random.default_rng(20260829)
        self.active = False
        self.feature_active = False
        self.phase = "idle"
        self.gdn_layer = None
        self.full_layer = None
        self.current_rollout = -1

    def reset(self, n_full, rollout_lengths, first_document):
        self.n_full = n_full
        self.n_ctx = n_full
        self.rollout_lengths = rollout_lengths
        self.first_document = first_document
        self.total_length = 0
        self.future_start = self.prefix_length + n_full + self.suffix_length
        self.feats = {}
        self.prefill_writes = 0
        self.writes_elsewhere = 0
        self.kernel_calls_other_rollouts = 0
        n_rollouts = len(rollout_lengths)
        self.label_coverage = np.zeros((n_rollouts, len(self.full_layers)), dtype=np.uint8)
        self.u_sum_kv = np.zeros((len(self.full_layers), N_KV, n_full), dtype=np.float32)
        self.u_max_kv = np.zeros((len(self.full_layers), N_KV, n_full), dtype=np.float32)
        self.a_sum_qh = np.zeros((len(self.full_layers), N_HEADS, n_full), dtype=np.float32)
        self.rows_total = 0
        self.gate_a_checks = 0
        self.gate_a_max_abs = 0.0
        self.gate_a_max_rel = 0.0
        self.gate_a_pass = True
        self.gate_b_rows = 0
        self.gate_b_max_rel = 0.0
        self.gate_c_sum_error = 0.0
        self.gate_c_attn_min = 1.0
        self.gate_c_attn_max = 0.0

    def start_rollout(self, rollout_index, total_length):
        self.current_rollout = rollout_index
        self.total_length = total_length

    def gdn_pre_hook(self, module, args, kwargs):
        self.gdn_layer = module.layer_idx

    def full_pre_hook(self, module, args, kwargs):
        self.full_layer = module.layer_idx

    def label_hook(self, module, args, kwargs, output):
        if not self.active:
            return

        hidden = kwargs["hidden_states"]
        cache = kwargs["past_key_values"]
        rollout_index = self.current_rollout
        n_rows = self.rollout_lengths[rollout_index]
        if hidden.shape[0] != 1 or hidden.shape[1] != self.total_length:
            raise RuntimeError(
                f"STOP: full-attention hook hidden shape {tuple(hidden.shape)}; "
                f"expected batch=1 length={self.total_length}"
            )
        if self.total_length != self.future_start + n_rows:
            raise RuntimeError(
                f"STOP: rollout {rollout_index} total length {self.total_length}; "
                f"expected {self.future_start + n_rows}"
            )
        li = module.layer_idx
        if self.full_layer != li:
            raise RuntimeError(f"STOP: full-attention pre-hook recorded layer {self.full_layer}, hook saw {li}")
        fi = self.full_index[li]
        if self.label_coverage[rollout_index, fi]:
            raise RuntimeError(f"STOP: duplicate label write for rollout {rollout_index}, full layer {li}")
        self.label_coverage[rollout_index, fi] += 1

        qg = module.q_proj(hidden).view(1, self.total_length, N_HEADS, HEAD_DIM * 2)
        q_raw, gate_raw = torch.chunk(qg, 2, dim=-1)
        queries = module.q_norm(q_raw).transpose(1, 2)
        cos, sin = kwargs["position_embeddings"]
        queries = Q.apply_rotary_pos_emb(queries, queries, cos, sin)[0]
        queries = queries[0, :, self.future_start:].float()

        layer_cache = cache.layers[li]
        keys = layer_cache.keys[0].float()
        values = layer_cache.values[0].float()
        expected = (N_KV, self.total_length, HEAD_DIM)
        if tuple(keys.shape) != expected or tuple(values.shape) != expected:
            raise RuntimeError(
                f"STOP: cache layer {li} key/value shapes {tuple(keys.shape)}/{tuple(values.shape)}; "
                f"expected {expected}"
            )

        grouped_q = queries.reshape(N_KV, N_GROUPS, n_rows, HEAD_DIM)
        logits = torch.matmul(grouped_q, keys[:, None].transpose(-2, -1)) / math.sqrt(HEAD_DIM)
        rows = torch.arange(n_rows, device=hidden.device)[:, None]
        columns = torch.arange(self.total_length, device=hidden.device)[None, :]
        causal = columns > self.future_start + rows
        logits.masked_fill_(causal[None, None], -torch.inf)
        attn = torch.softmax(logits, dim=-1, dtype=torch.float32)

        sum_error = (attn.sum(-1) - 1).abs().max().item()
        attn_min = attn.min().item()
        attn_max = attn.max().item()
        self.gate_c_sum_error = max(self.gate_c_sum_error, sum_error)
        self.gate_c_attn_min = min(self.gate_c_attn_min, attn_min)
        self.gate_c_attn_max = max(self.gate_c_attn_max, attn_max)
        if sum_error > 1e-4 or attn_min < 0 or attn_max > 1:
            raise RuntimeError(
                f"STOP: GATE-C attention failed at rollout {rollout_index}, layer {li}: "
                f"row_sum_max_error={sum_error:.8g} min={attn_min:.8g} max={attn_max:.8g}"
            )

        o_grouped = torch.matmul(attn, values[:, None])
        context_attn = attn[..., self.prefix_length:self.prefix_length + self.n_ctx]
        c_all = context_attn / (1 - context_attn).clamp_min(1e-6)
        metric = self.metrics[li]
        u_layer = torch.empty(
            (N_KV, n_rows, self.n_ctx), dtype=torch.float32, device=hidden.device
        )
        for kv in range(N_KV):
            o_kv = o_grouped[kv]
            v_ctx = values[kv, self.prefix_length:self.prefix_length + self.n_ctx]
            v_ctx_t = v_ctx.transpose(0, 1)
            a = torch.empty(
                (N_GROUPS, N_GROUPS, self.n_ctx), dtype=torch.float32, device=hidden.device
            )
            b = torch.empty(
                (N_GROUPS, N_GROUPS, n_rows, self.n_ctx),
                dtype=torch.float32,
                device=hidden.device,
            )
            d = torch.empty(
                (N_GROUPS, N_GROUPS, n_rows), dtype=torch.float32, device=hidden.device
            )
            for g in range(N_GROUPS):
                for h in range(N_GROUPS):
                    m = metric[kv, g, h]
                    a[g, h] = ((v_ctx @ m) * v_ctx).sum(-1)
                    o_m = o_kv[g] @ m
                    b[g, h] = o_m @ v_ctx_t
                    d[g, h] = (o_m * o_kv[h]).sum(-1)
            term = a[:, :, None, :] - b.transpose(0, 1) - b + d[:, :, :, None]
            c = c_all[kv]
            sq = torch.einsum("grn,hrn,ghrn->rn", c, c, term)
            u_layer[kv] = sq.clamp_min(0).sqrt()

        self.u_sum_kv[fi] += u_layer.sum(1).cpu().numpy()
        self.u_max_kv[fi] = np.maximum(self.u_max_kv[fi], u_layer.amax(1).cpu().numpy())
        self.a_sum_qh[fi] += (
            context_attn.reshape(N_HEADS, n_rows, self.n_ctx).sum(1).cpu().numpy()
        )

        o_weight = module.o_proj.weight.float()
        if self.first_document and rollout_index == 0 and fi in (0, 5, 10, 15):
            for _ in range(4):
                kv = int(self.rng.integers(N_KV))
                r = int(self.rng.integers(n_rows))
                choices = (
                    int(context_attn[kv, :, r].sum(0).argmax().item()),
                    int(self.rng.integers(self.n_ctx)),
                )
                for i in choices:
                    masked_logits = logits[kv, :, r].clone()
                    masked_logits[:, self.prefix_length + i] = -torch.inf
                    a_prime = torch.softmax(masked_logits, dim=-1, dtype=torch.float32)
                    o_prime = torch.matmul(a_prime, values[kv])
                    delta = torch.zeros(HIDDEN_SIZE, dtype=torch.float32, device=hidden.device)
                    for g in range(N_GROUPS):
                        h = kv * N_GROUPS + g
                        delta += torch.mv(
                            o_weight[:, h * HEAD_DIM:(h + 1) * HEAD_DIM],
                            o_grouped[kv, g, r] - o_prime[g],
                        )
                    direct = torch.linalg.vector_norm(delta)
                    closed = u_layer[kv, r, i]
                    absolute = (closed - direct).abs()
                    relative = absolute / direct.clamp_min(1e-12)
                    u_max = u_layer[kv, r].max()
                    self.gate_a_checks += 1
                    self.gate_a_max_abs = max(self.gate_a_max_abs, absolute.item())
                    self.gate_a_max_rel = max(self.gate_a_max_rel, relative.item())
                    if os.environ.get("U_GATE_A_VERBOSE"):
                        print(f"  gateA fi={fi} kv={kv} r={r} i={i} attn_sum={context_attn[kv, :, r, i].sum().item():.3g} "
                              f"direct={direct.item():.6g} closed={closed.item():.6g} row_umax={u_max.item():.4g} "
                              f"{'ok' if absolute.item() <= 1e-3 * direct.item() + 1e-4 * u_max.item() else 'FAIL'}", flush=True)
                    if absolute.item() > 1e-3 * direct.item() + 1e-4 * u_max.item():
                        self.gate_a_pass = False

        o_rows = o_grouped.permute(2, 0, 1, 3).reshape(n_rows, N_HEADS * HEAD_DIM)
        gate_rows = torch.sigmoid(gate_raw[0, self.future_start:].float()).reshape(
            n_rows, N_HEADS * HEAD_DIM
        )
        actual = output[0][0, self.future_start:].float()
        if not self.first_document:
            o_rows = o_rows[-1:]
            gate_rows = gate_rows[-1:]
            actual = actual[-1:]
        bias = module.o_proj.bias.float() if module.o_proj.bias is not None else None
        reproduced = F.linear(o_rows * gate_rows, o_weight, bias)
        relative = (
            torch.linalg.vector_norm(reproduced - actual, dim=-1)
            / torch.linalg.vector_norm(actual, dim=-1).clamp_min(1e-12)
        )
        self.gate_b_rows += relative.numel()
        self.gate_b_max_rel = max(self.gate_b_max_rel, relative.max().item())

    def check_gates(self, doc_index):
        if self.first_document:
            gate_a_ok = self.gate_a_pass and self.gate_a_checks == 32
            print(
                f"GATE-A doc={doc_index} checks={self.gate_a_checks} "
                f"max_absolute_error={self.gate_a_max_abs:.8g} "
                f"max_relative_error={self.gate_a_max_rel:.8g} "
                f"{'PASS' if gate_a_ok else 'FAIL'}",
                flush=True,
            )
            if not gate_a_ok:
                raise RuntimeError("STOP: GATE-A joint closed-form check failed")

        gate_b_ok = self.gate_b_max_rel < 5e-2
        print(
            f"GATE-B doc={doc_index} checked_rows={self.gate_b_rows} "
            f"max_relative_l2_error={self.gate_b_max_rel:.8g} "
            f"{'PASS' if gate_b_ok else 'FAIL'}",
            flush=True,
        )
        if not gate_b_ok:
            raise RuntimeError("STOP: GATE-B module reproduction failed")

        expected_other = len(self.linear_layers) * (len(self.rollout_lengths) - 1)
        gate3_ok = (
            self.prefill_writes == len(self.linear_layers)
            and self.writes_elsewhere == 0
            and self.kernel_calls_other_rollouts == expected_other
        )
        print(
            f"GATE3 doc={doc_index} prefill_writes={self.prefill_writes} "
            f"writes_elsewhere={self.writes_elsewhere} "
            f"kernel_calls_other_rollouts={self.kernel_calls_other_rollouts} "
            f"expected_other_rollout_calls={expected_other} "
            f"{'PASS' if gate3_ok else 'FAIL'}",
            flush=True,
        )
        if not gate3_ok:
            raise RuntimeError("STOP: GATE3 GDN feature-write check failed")


recorder = None
original_rule = Q.torch_chunk_gated_delta_rule


def patched_rule(
    query,
    key,
    value,
    g,
    beta,
    chunk_size=64,
    initial_state=None,
    output_final_state=False,
    use_qk_l2norm_in_kernel=False,
    **kwargs,
):
    """Capture beta, g, and value norm from the stock GDN kernel inputs."""
    rec = recorder
    if rec.feature_active:
        if rec.phase != "rollout" or rec.current_rollout != 0:
            rec.writes_elsewhere += 1
            raise RuntimeError("STOP: GDN feature capture active outside the first rollout")
        n_capture = rec.total_length
        assert value.shape[1] == n_capture, (
            f"STOP: GDN captured {value.shape[1]} positions, expected {n_capture}"
        )
        layer = rec.gdn_layer
        assert layer not in rec.feats, f"STOP: duplicate GDN feature write for layer {layer}"
        rec.feats[layer] = torch.stack(
            (
                beta[0, :n_capture].float(),
                g[0, :n_capture].float(),
                value[0, :n_capture].float().norm(dim=-1),
            ),
            dim=-1,
        ).half().cpu().numpy()
        rec.prefill_writes += 1
    elif rec.active and rec.current_rollout > 0:
        rec.kernel_calls_other_rollouts += 1
    return original_rule(
        query,
        key,
        value,
        g=g,
        beta=beta,
        chunk_size=chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
        **kwargs,
    )


def chat_split(tokenizer):
    if not tokenizer.chat_template:
        raise RuntimeError("STOP: tokenizer has no chat template")
    dummy = "__CONTEXT_RECONSTRUCTION_SPLIT_7B91E6__"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": dummy}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if rendered.count(dummy) != 1:
        raise RuntimeError(f"STOP: dummy context occurred {rendered.count(dummy)} times in rendered chat")
    prefix_text, suffix_text = rendered.split(dummy)
    prefix_ids = tokenizer.encode(prefix_text, return_tensors="pt", add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_text, return_tensors="pt", add_special_tokens=False)
    return prefix_text, suffix_text, prefix_ids, suffix_ids


def gpu_free_mib():
    output = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(output.splitlines()[0].strip())


def load_rollouts(path):
    rows = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if line.strip():
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError(f"line {line_number} is not an object")
                    rows.append(row)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        raise SystemExit(f"STOP: invalid --rollouts file: {error}")
    if not rows:
        raise SystemExit("STOP: --rollouts contains no records")
    formats = {row.get("format") for row in rows}
    if len(formats) != 1 or next(iter(formats)) not in {"assistant", "continue"}:
        raise SystemExit(f"STOP: rollout format must be one shared assistant/continue value, found {formats}")
    return rows, next(iter(formats))


@torch.inference_mode()
def main():
    global recorder
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=os.environ.get("KVC_MODEL", str(REPO / "models/Qwen3.8-27B")))
    parser.add_argument("--docs", required=True)
    parser.add_argument("--rollouts", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-ctx", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_ctx <= 0:
        raise SystemExit("STOP: --max-ctx must be positive")
    if args.limit < 0:
        raise SystemExit("STOP: --limit must be nonnegative")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    try:
        prefix_text, suffix_text, prefix_ids, suffix_ids = chat_split(tokenizer)
    except RuntimeError as error:
        raise SystemExit(str(error))
    prefix_length = prefix_ids.shape[1]
    if prefix_length != 3 or suffix_ids.shape[1] != 9:
        raise SystemExit(
            f"STOP: chat split has prefix/suffix lengths {prefix_length}/{suffix_ids.shape[1]}, expected 3/9"
        )

    with open(args.docs, encoding="utf-8") as handle:
        docs = json.load(handle)
    if not isinstance(docs, list):
        raise SystemExit("STOP: --docs must contain a JSON list")
    rollout_rows, rollout_format = load_rollouts(args.rollouts)
    vocab_size = len(tokenizer)   # hoisted: len() of a fast tokenizer is slow, never call it per token
    suffix_active = suffix_ids if rollout_format == "assistant" else suffix_ids[:, :0]
    suffix_length = suffix_active.shape[1]
    print(
        f"prefix_token_count={prefix_length} suffix_token_count={suffix_length} "
        f"format={rollout_format}",
        flush=True,
    )

    if args.limit:
        docs = docs[:args.limit]
    if len(rollout_rows) < len(docs):
        raise SystemExit(
            f"STOP: rollout record count {len(rollout_rows)} is less than selected document count {len(docs)}"
        )
    os.makedirs(args.out_dir, exist_ok=True)

    work = []
    for doc_index, doc in enumerate(docs):
        row = rollout_rows[doc_index]
        if not isinstance(doc, dict) or not isinstance(doc.get("ctx"), str):
            raise SystemExit(f"STOP: document {doc_index} has no string ctx")
        if type(row.get("index")) is not int or row["index"] != doc_index:
            raise SystemExit(
                f"STOP: rollout row {doc_index} has index {row.get('index')!r}, expected {doc_index}"
            )
        doc_id = str(doc.get("id", doc_index))
        if row.get("doc_id") != doc_id:
            raise SystemExit(
                f"STOP: rollout row {doc_index} doc_id {row.get('doc_id')!r} != corpus {doc_id!r}"
            )
        subset = str(doc.get("subset", doc.get("source", "")))
        if row.get("subset") != subset:
            raise SystemExit(
                f"STOP: rollout row {doc_index} subset {row.get('subset')!r} != corpus {subset!r}"
            )
        ctx_ids = tokenizer(doc["ctx"], add_special_tokens=False).input_ids[-args.max_ctx:]
        n_full = len(ctx_ids)
        if not n_full:
            raise SystemExit(f"STOP: document {doc_index} has an empty tokenized context")
        if type(row.get("n_full")) is not int or row["n_full"] != n_full:
            raise SystemExit(
                f"STOP: rollout row {doc_index} n_full {row.get('n_full')!r} != retokenized {n_full}"
            )
        expected_prompt = prefix_length + n_full + suffix_length
        if type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] != expected_prompt:
            raise SystemExit(
                f"STOP: rollout row {doc_index} prompt_tokens {row.get('prompt_tokens')!r} "
                f"!= recomputed {expected_prompt}"
            )
        rollouts = row.get("rollouts")
        if not isinstance(rollouts, list) or not rollouts:
            raise SystemExit(f"STOP: rollout row {doc_index} has no rollouts")
        rollout_ids = []
        for rollout_index, rollout in enumerate(rollouts):
            if not isinstance(rollout, dict):
                raise SystemExit(f"STOP: doc {doc_index} rollout {rollout_index} is not an object")
            ids = rollout.get("ids")
            if (
                not isinstance(ids, list)
                or not ids
                or any(type(token) is not int or token < 0 or token >= vocab_size for token in ids)
            ):
                raise SystemExit(f"STOP: doc {doc_index} rollout {rollout_index} has invalid ids")
            if not isinstance(rollout.get("text"), str) or rollout.get("finish") not in {"stop", "length"}:
                raise SystemExit(f"STOP: doc {doc_index} rollout {rollout_index} has invalid text/finish")
            rollout_ids.append(ids)
        dest = os.path.join(args.out_dir, f"doc_{doc_index:05d}.npz")
        if args.resume and os.path.exists(dest):
            print(f"[{doc_index}] resume skip {dest}", flush=True)
            continue
        lengths = [len(ids) for ids in rollout_ids]
        print(
            f"rollout doc={doc_index} doc_id={doc_id!r} n_full={n_full} "
            f"prompt_tokens={expected_prompt} rollout_lengths={lengths}",
            flush=True,
        )
        work.append((doc_index, doc, row, dest, ctx_ids, rollout_ids))
    if not work:
        print("done: no documents to process", flush=True)
        return

    free_mib = gpu_free_mib()
    print(f"GPU free before run: {free_mib} MiB", flush=True)
    if free_mib < 60000:
        raise SystemExit(f"STOP: GPU has {free_mib} MiB free; require >= 60000 MiB")

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
    ).eval()
    layers = model.model.language_model.layers
    layer_types = model.config.text_config.layer_types
    linear_layers = [i for i, layer_type in enumerate(layer_types) if layer_type == "linear_attention"]
    full_layers = [i for i, layer_type in enumerate(layer_types) if layer_type == "full_attention"]
    if len(linear_layers) != 48 or len(full_layers) != 16:
        raise SystemExit(
            f"STOP: expected 48 linear and 16 full layers, found {len(linear_layers)} and {len(full_layers)}"
        )
    bad_widths = [
        (li, layers[li].self_attn.q_proj.out_features)
        for li in full_layers
        if layers[li].self_attn.q_proj.out_features != N_HEADS * HEAD_DIM * 2
    ]
    if bad_widths:
        raise SystemExit(f"STOP: q_proj output width differs from {N_HEADS * HEAD_DIM * 2}: {bad_widths}")
    print(f"linear_layers={linear_layers}", flush=True)
    print(f"full_layers={full_layers}", flush=True)

    metrics = {}
    for li in full_layers:
        attention = layers[li].self_attn
        weight = (
            attention.o_proj.weight.float()
            .view(HIDDEN_SIZE, N_KV, N_GROUPS, HEAD_DIM)
            .permute(1, 2, 3, 0)
            .contiguous()
        )
        metric = torch.empty(
            (N_KV, N_GROUPS, N_GROUPS, HEAD_DIM, HEAD_DIM),
            dtype=torch.float32,
            device=weight.device,
        )
        for kv in range(N_KV):
            for g in range(N_GROUPS):
                for h in range(g, N_GROUPS):
                    block = weight[kv, g] @ weight[kv, h].transpose(0, 1)
                    metric[kv, g, h] = block
                    metric[kv, h, g] = block.transpose(0, 1)
        metrics[li] = metric
        del weight
    print("precomputed float32 W_O cross-head metrics", flush=True)

    recorder = Recorder(full_layers, linear_layers, metrics, prefix_length, suffix_length)
    handles = []
    Q.torch_chunk_gated_delta_rule = patched_rule
    try:
        for li in linear_layers:
            handles.append(
                layers[li].linear_attn.register_forward_pre_hook(
                    recorder.gdn_pre_hook, with_kwargs=True
                )
            )
        for li in full_layers:
            attention = layers[li].self_attn
            handles.append(
                attention.register_forward_pre_hook(recorder.full_pre_hook, with_kwargs=True)
            )
            handles.append(attention.register_forward_hook(recorder.label_hook, with_kwargs=True))

        device = torch.device("cuda:0")
        for processed_index, (doc_index, doc, row, dest, ctx_ids, rollout_ids) in enumerate(work):
            lengths = [len(ids) for ids in rollout_ids]
            recorder.reset(len(ctx_ids), lengths, processed_index == 0)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            started = time.perf_counter()
            base = torch.cat(
                (prefix_ids, torch.tensor([ctx_ids], dtype=torch.long), suffix_active), dim=1
            )
            for rollout_index, ids in enumerate(rollout_ids):
                model_ids = torch.cat((base, torch.tensor([ids], dtype=torch.long)), dim=1).to(device)
                recorder.start_rollout(rollout_index, model_ids.shape[1])
                recorder.phase = "rollout"
                recorder.active = True
                recorder.feature_active = rollout_index == 0
                try:
                    rollout_output = model(input_ids=model_ids, use_cache=True, logits_to_keep=1)
                finally:
                    recorder.active = False
                    recorder.feature_active = False
                    recorder.phase = "idle"
                if not np.all(recorder.label_coverage[rollout_index] == 1):
                    raise RuntimeError(
                        f"STOP: rollout {rollout_index} label coverage "
                        f"{recorder.label_coverage[rollout_index].tolist()}"
                    )
                recorder.rows_total += len(ids)
                del rollout_output, model_ids
            del base
            torch.cuda.synchronize()
            wall = time.perf_counter() - started
            peak = torch.cuda.max_memory_allocated()

            recorder.check_gates(doc_index)
            n = len(ctx_ids)
            u_mean_kv = (recorder.u_sum_kv / recorder.rows_total).astype(np.float32)
            label_ur_scale = u_mean_kv.max(axis=2).astype(np.float32)
            label_ur = (
                u_mean_kv / np.maximum(label_ur_scale[:, :, None], np.float32(1e-12))
            ).astype(np.float16)
            label_qh = (recorder.a_sum_qh / recorder.rows_total).astype(np.float32)
            feats = np.stack([recorder.feats[li] for li in linear_layers])[
                :, prefix_length:prefix_length + n
            ]
            arrays = (
                feats,
                label_ur,
                label_ur_scale,
                u_mean_kv,
                recorder.u_max_kv,
                label_qh,
            )
            coverage_ok = bool(np.all(recorder.label_coverage == 1))
            finite_ok = all(np.isfinite(array).all() for array in arrays)
            nonnegative_ok = bool(np.all(label_ur >= 0))
            alignment_ok = (
                feats.shape == (48, n, 48, 3)
                and feats.dtype == np.float16
                and label_ur.shape == (16, 4, n)
                and label_ur.dtype == np.float16
                and label_qh.shape == (16, 24, n)
                and label_qh.dtype == np.float32
            )
            rows_ok = recorder.rows_total == sum(lengths)
            input_alignment_ok = (
                row["n_full"] == n
                and row["doc_id"] == str(doc.get("id", doc_index))
                and row["prompt_tokens"] == prefix_length + n + suffix_length
            )
            gate_c_ok = (
                coverage_ok
                and finite_ok
                and nonnegative_ok
                and alignment_ok
                and rows_ok
                and input_alignment_ok
            )
            print(
                f"GATE-C doc={doc_index} attention_row_sum_max_error={recorder.gate_c_sum_error:.8g} "
                f"attention_min={recorder.gate_c_attn_min:.8g} "
                f"attention_max={recorder.gate_c_attn_max:.8g} "
                f"coverage_min={recorder.label_coverage.min()} "
                f"coverage_max={recorder.label_coverage.max()} arrays_finite={finite_ok} "
                f"label_ur_nonnegative={nonnegative_ok} alignment={alignment_ok} "
                f"rows_total={recorder.rows_total} expected_rows={sum(lengths)} "
                f"input_alignment={input_alignment_ok} {'PASS' if gate_c_ok else 'FAIL'}",
                flush=True,
            )
            if not gate_c_ok:
                raise RuntimeError("STOP: GATE-C saved-array, coverage, or input check failed")

            meta = {
                "format": rollout_format,
                "sampling": row.get("sampling"),
                "score_definition": SCORE_DEFINITION,
                "aggregation": "mean over all rollout tokens",
                "feature_columns": FEATURE_COLUMNS,
                "label_keys": [
                    "label_ur",
                    "label_ur_scale",
                    "u_mean_kv",
                    "u_max_kv",
                    "label_qh",
                ],
                "prefix_text": prefix_text,
                "suffix_text": suffix_text if rollout_format == "assistant" else "",
                "prefix_token_count": prefix_length,
                "suffix_token_count": suffix_length,
                "features_captured_with_chat_prefix": True,
            }
            subset = str(doc.get("subset", doc.get("source", "")))
            doc_id = str(doc.get("id", doc_index))
            np.savez_compressed(
                dest,
                feats=feats,
                label_ur=label_ur,
                label_ur_scale=label_ur_scale,
                u_mean_kv=u_mean_kv,
                u_max_kv=recorder.u_max_kv,
                label_qh=label_qh,
                n_ctx=np.int64(n),
                n_full=np.int64(n),
                n_rollouts=np.int64(len(rollout_ids)),
                n_rows=np.int64(recorder.rows_total),
                rollout_lengths=np.asarray(lengths, dtype=np.int64),
                prefix_length=np.int64(prefix_length),
                suffix_length=np.int64(suffix_length),
                full_layers=np.asarray(full_layers, dtype=np.int64),
                linear_layers=np.asarray(linear_layers, dtype=np.int64),
                doc_id=np.asarray(doc_id),
                subset=np.asarray(subset),
                meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
            )
            zero_fraction = float(np.mean(label_ur == 0))
            u_stats = (
                float(u_mean_kv.min()),
                float(np.median(u_mean_kv)),
                float(u_mean_kv.max()),
            )
            print(
                f"GATE2 doc={doc_index} doc_id={doc_id!r} wall_seconds={wall:.6f} "
                f"peak_bytes={peak} rollout_lengths={lengths}",
                flush=True,
            )
            print(
                f"saved={dest} feats_shape={feats.shape} label_ur_shape={label_ur.shape} "
                f"n={n} n_rows={recorder.rows_total}",
                flush=True,
            )
            print(
                f"label_summary doc={doc_index} label_ur_zero_fraction={zero_fraction:.8f} "
                f"u_mean_kv_min_median_max={u_stats[0]:.8g}/{u_stats[1]:.8g}/{u_stats[2]:.8g} "
                f"u_max_kv_max={recorder.u_max_kv.max():.8g}",
                flush=True,
            )
            torch.cuda.empty_cache()
    finally:
        recorder.active = False
        recorder.feature_active = False
        recorder.phase = "idle"
        for handle in handles:
            handle.remove()
        Q.torch_chunk_gated_delta_rule = original_rule
    print("done", flush=True)


if __name__ == "__main__":
    main()
