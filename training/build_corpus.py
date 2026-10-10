#!/usr/bin/env python3
"""Build the estimator training corpus and the TriAttention calibration text.

The corpus is the first 505 documents of 750 to 1,250 tokens (Qwen3.8-27B tokenizer, duplicates removed) of
each of nine subsets of nvidia/Nemotron-Pretraining-Dataset-sample, the last five of each subset held out
for validation: 2,428 documents. Outputs, verified by sha256:
  data/corpus/nemotron_docs.json    the corpus (list of {subset, id, mode, ctx, cont})
  data/corpus/tri_calib_text.txt    the first 72 training documents joined by blank lines

usage (CPU): uv run --no-project --with datasets==5.0.1 --with transformers==5.15.1 \
                 python training/build_corpus.py [--tokenizer models/Qwen3.8-27B]
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO = Path(__file__).resolve().parents[1]
OUT_DIR = REPO / "data/corpus"
DATASET_ID = "nvidia/Nemotron-Pretraining-Dataset-sample"
REVISION = "3ad096e6394e487bb4f778733300da85275bb449"
SUBSETS = (
    "Nemotron-CC-MATH",
    "Nemotron-CC-High-Quality",
    "Nemotron-CC-High-Quality-Synthetic",
    "Nemotron-CC-Diverse-QA",
    "Nemotron-CC-Translated-Diverse-QA",
    "Nemotron-Synthetic-Code",
    "Nemotron-SFT-Code",
    "Nemotron-SFT-General",
    "Nemotron-SFT-MATH",
)
MIN_TOKENS = 750
MAX_TOKENS = 1250
TRAIN_PER_SUBSET = 500
VALIDATION_PER_SUBSET = 5
DOCS_SHA256 = "1a081a9aa43eebbd90a4887b92bf36ec66fd53e118da182ac2e99b1d660a21c8"
CALIBRATION_DOCUMENTS = 72
CALIBRATION_SHA256 = "1757de2e435e8b3f159b45392f6cc2aa0e0c866bf933af393381a62a38329ddf"


def build_documents(tokenizer):
    from datasets import load_dataset

    documents, seen = [], set()
    for subset in SUBSETS:
        eligible = []
        rows = load_dataset(DATASET_ID, subset, split="train", revision=REVISION)
        for index, row in enumerate(rows):
            context = row.get("text")
            if not isinstance(context, str) or not context.strip():
                continue
            length = len(tokenizer(context, add_special_tokens=False).input_ids)
            if length < MIN_TOKENS or length > MAX_TOKENS or context in seen:
                continue
            seen.add(context)
            eligible.append((str(row.get("id", index)), context))
        selected = eligible[: TRAIN_PER_SUBSET + VALIDATION_PER_SUBSET]
        validation = min(VALIDATION_PER_SUBSET, len(selected))
        modes = ["train"] * (len(selected) - validation) + ["validation"] * validation
        for (doc_id, context), mode in zip(selected, modes):
            documents.append({"subset": subset, "id": doc_id, "mode": mode, "ctx": context, "cont": ""})
        print(f"{subset}: {len(selected)} documents", flush=True)
    return documents


def calibration_text(documents):
    train = [doc["ctx"] for doc in documents if doc["mode"] == "train"]
    return "\n\n".join(train[:CALIBRATION_DOCUMENTS])


def write_verified(path, data, sha256):
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise SystemExit(f"{path.name}: sha256 {actual} does not match the expected {sha256}")
    path.write_bytes(data)
    print(f"wrote {path.relative_to(REPO) if path.is_relative_to(REPO) else path} ({len(data)} bytes, sha256 ok)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default=str(REPO / "models/Qwen3.8-27B"),
                        help="Qwen3.8-27B tokenizer directory or Hugging Face id")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    documents = build_documents(tokenizer)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    docs = (json.dumps(documents, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    write_verified(args.out_dir / "nemotron_docs.json", docs, DOCS_SHA256)
    write_verified(args.out_dir / "tri_calib_text.txt", calibration_text(documents).encode("utf-8"),
                   CALIBRATION_SHA256)


if __name__ == "__main__":
    main()
