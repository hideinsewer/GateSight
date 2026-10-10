#!/usr/bin/env python3
import atexit
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("VLLM_PLUGINS", "qwen38next_kvc")

import numpy as np
import qwen38next_kvc
from vllm import LLM, SamplingParams

from paths import MODELS, RESULTS

MODEL = os.environ.get("KVC_MODEL", str(MODELS / "Qwen3.8-Flash-Next-FP8"))


def calibration_ids(directory, limit):
    ids = []
    files = []
    for path in sorted(directory.glob("doc_*.json")):
        row = json.loads(path.read_text())
        ids.extend(map(int, row["context_ids"]))
        files.append(path.name)
        if len(ids) >= limit:
            break
    ids = ids[:limit]
    ids = ids[: len(ids) // 4 * 4]
    assert len(ids) == limit and len(ids) % 4 == 0
    return ids, files


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir", type=Path,
        default=RESULTS / "qwen38_flash_next_training/rollouts",
    )
    parser.add_argument("--tokens", type=int, default=32768)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert args.tokens > 0 and args.tokens % 4 == 0
    if args.out.exists():
        raise FileExistsError(args.out)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ids, files = calibration_ids(args.input_dir, args.tokens)
    digest = hashlib.sha256(np.asarray(ids, dtype=np.int32).tobytes()).hexdigest()
    plugin_path = os.path.abspath(qwen38next_kvc.__file__)
    assert Path(plugin_path).resolve().parent.name == "qwen38next_kvc"
    print(
        f"TRI_CALIBRATION tokens={len(ids)} files={len(files)} sha256={digest} "
        f"plugin={plugin_path}",
        flush=True,
    )
    llm = LLM(
        model=MODEL,
        dtype="bfloat16",
        tensor_parallel_size=int(os.environ.get("KVC_TP", "1")),
        max_model_len=len(ids) + 128,
        max_num_seqs=1,
        max_num_batched_tokens=8192,
        gpu_memory_utilization=float(os.environ.get("KVC_GPU_UTIL", "0.90")),
        enforce_eager=True,
        enable_prefix_caching=False,
        async_scheduling=False,
        enable_flashinfer_autotune=False,
        language_model_only=True,
        limit_mm_per_prompt={"image": 0, "video": 0},
        seed=0,
    )
    atexit.register(llm.llm_engine.engine_core.shutdown)
    output = llm.generate(
        [{"prompt_token_ids": ids}],
        SamplingParams(
            temperature=0.0,
            max_tokens=1,
            extra_args={"kvc": {
                "compact_at": len(ids),
                "p": 1.0,
                "protect": 0,
                "method": "triattention",
                "budget": "flat",
                "tri_dump": str(args.out),
            }},
        ),
        use_tqdm=False,
    )[0]
    np.savez(args.out, **qwen38next_kvc.tri_stats(llm, output.request_id))
    qwen38next_kvc.pop_stats(llm, output.request_id)
    with np.load(args.out) as source:
        expected = (12, 24, 128)
        for name in ("q_mean_real", "q_mean_imag", "q_abs_mean"):
            assert source[name].shape == expected and source[name].dtype == np.float32
        print("TRI_CALIBRATION_PASS", json.loads(str(source["meta"])), flush=True)


if __name__ == "__main__":
    main()
