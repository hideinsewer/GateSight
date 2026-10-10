#!/usr/bin/env python3
"""Training label: the utility of every KV entry maximised over all rollout tokens.
Reads <recordings>/doc_XXXXX.npz (u_max_kv [16,4,n] float32) and writes <labels>/doc_XXXXX.npz with
label_umax [16,4,n] float16 (max-normalised per (layer, kv)), n_ctx, doc_id, subset -- aligned 1:1 by index."""
import argparse, glob, json, os
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[2] / "results/qwen38_27b_training"
ap = argparse.ArgumentParser()
ap.add_argument("--rec", default=str(OUT / "recordings"))
ap.add_argument("--out", default=str(OUT / "labels"))
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
files = sorted(glob.glob(os.path.join(a.rec, "doc_*.npz")))
if a.limit:
    files = files[: a.limit]
os.makedirs(a.out, exist_ok=True)
for k, path in enumerate(files):
    with np.load(path) as r:
        umax = r["u_max_kv"].astype(np.float32)
        n, doc_id, subset = int(r["n_ctx"]), str(r["doc_id"]), str(r["subset"])
    assert umax.shape == (16, 4, n) and np.isfinite(umax).all() and (umax >= 0).all(), path
    scale = umax.max(2, keepdims=True)
    lab = (umax / np.maximum(scale, 1e-12)).astype(np.float16)
    np.savez_compressed(os.path.join(a.out, os.path.basename(path)), label_umax=lab, label_umax_scale=scale[..., 0],
                        n_ctx=np.int64(n), doc_id=np.asarray(doc_id), subset=np.asarray(subset),
                        meta_json=np.asarray(json.dumps({"definition": "u_max_kv of the rollout recording (max over all rollout tokens of the joint-head LOO influence), max-normalised per (layer, kv)", "source": path})))
    if (k + 1) % 400 == 0:
        print(f"{k + 1}/{len(files)}", flush=True)
print(f"done: {len(files)} -> {a.out}", flush=True)
