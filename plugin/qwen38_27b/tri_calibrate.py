#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=32768)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    assert args.max_length > 0

    input_bytes = args.input.read_bytes()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    token_ids = tokenizer(
        input_bytes.decode(), add_special_tokens=False
    ).input_ids[: args.max_length]
    assert token_ids, "calibration input tokenized to zero tokens"
    token_count = len(token_ids)
    print(f"tokenized_length={token_count}", file=sys.stderr)

    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map=args.device,
        attn_implementation="sdpa",
    ).eval()
    language_model = model.model.language_model
    layer_types = model.config.text_config.layer_types
    full_layers = [
        i for i, layer_type in enumerate(layer_types)
        if layer_type == "full_attention"
    ]
    expected_full_layers = list(range(3, 64, 4))
    assert len(layer_types) == 64 and full_layers == expected_full_layers, (
        f"expected full-attention layers {expected_full_layers}, got {full_layers}"
    )

    captures = [None] * 16
    handles = []

    def capture(fi, layer_index):
        def hook(_module, _inputs, output):
            assert captures[fi] is None, f"layer {layer_index} q_norm ran twice"
            assert tuple(output.shape[:1]) == (1,) and tuple(output.shape[-2:]) == (
                24,
                256,
            ), f"unexpected q_norm output at layer {layer_index}: {tuple(output.shape)}"
            captures[fi] = output.detach().reshape(token_count, 24, 256).to(
                device="cpu", dtype=torch.float32
            )
            print(
                f"captured_full_layer={fi} model_layer={layer_index} "
                f"shape={tuple(captures[fi].shape)}",
                file=sys.stderr,
            )

        return hook

    for fi, layer_index in enumerate(full_layers):
        handles.append(
            language_model.layers[layer_index].self_attn.q_norm.register_forward_hook(
                capture(fi, layer_index)
            )
        )

    device = torch.device(args.device)
    input_ids = torch.tensor([token_ids], device=device)
    position_ids = torch.arange(token_count, device=device)[None]
    try:
        with torch.no_grad():
            language_model(
                input_ids=input_ids,
                position_ids=position_ids,
                attention_mask={
                    "full_attention": None,
                    "linear_attention": None,
                },
                use_cache=False,
            )
    finally:
        for handle in handles:
            handle.remove()
    assert all(value is not None for value in captures), "missing q_norm captures"

    means_real, means_imag, means_abs = [], [], []
    for query in captures:
        q_re = torch.cat((query[..., :32], query[..., 64:160]), dim=-1)
        q_im = torch.cat((query[..., 32:64], query[..., 160:256]), dim=-1)
        means_real.append(q_re.mean(0))
        means_imag.append(q_im.mean(0))
        means_abs.append(torch.sqrt(q_re.square() + q_im.square()).mean(0))
    q_mean_real = torch.stack(means_real).numpy()
    q_mean_imag = torch.stack(means_imag).numpy()
    q_abs_mean = torch.stack(means_abs).numpy()
    expected = (16, 24, 128)
    assert q_mean_real.shape == q_mean_imag.shape == q_abs_mean.shape == expected
    assert q_mean_real.dtype == q_mean_imag.dtype == q_abs_mean.dtype == np.float32

    meta = {
        "rope_theta": 1e7,
        "rotary_dim": 64,
        "head_dim": 256,
        "pair_layout": "rotary f:(f,f+32) f<32; nope f:(64+f-32,160+f-32)",
        "freq_scale_sq": "identity (rope_type default, attention_scaling 1.0)",
        "hook": "q_norm output (post-norm, pre-RoPE)",
        "calib_tokens": token_count,
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "model_path": args.model.name,
    }
    np.savez(
        args.output,
        q_mean_real=q_mean_real,
        q_mean_imag=q_mean_imag,
        q_abs_mean=q_abs_mean,
        meta=np.asarray(json.dumps(meta)),
    )


if __name__ == "__main__":
    main()
