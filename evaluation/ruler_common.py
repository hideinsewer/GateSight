"""Shared RULER-4096 data, prompts, and scoring."""

import hashlib
from pathlib import Path

from paths import DATA

PARQUET = DATA / "ruler_4096/test-00000-of-00001.parquet"
PARQUET_SHA256 = "667695812d8aaa61bd4b8582b78216694cfe90dea8253e420692b9d4b574c74c"
TASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery", "vt", "cwe", "fwe", "qa_1", "qa_2",
)
BUDGETS = (0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1)
CHAT_HEAD = "<|im_start|>user\n"
CHAT_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
MAX_CTX = 12288
PROTECT_CAP = 256
PART_MATCH = {"qa_1", "qa_2"}


def instruction_tokens(context, tok, cap):
    i = context.find("\n")
    if i < 0 or i > 2000:
        return 0
    ids = tok(CHAT_HEAD + context[:i + 1], add_special_tokens=False).input_ids
    return min(len(ids), cap)


def ruler_score(pred, answers, task):
    value = pred.lower()
    hits = [1.0 if str(answer).lower() in value else 0.0 for answer in answers]
    return max(hits) if task in PART_MATCH else sum(hits) / len(hits)


def parquet_sha256(parquet):
    digest = hashlib.sha256()
    with Path(parquet).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != PARQUET_SHA256:
        raise ValueError(f"RULER parquet sha256 mismatch: {actual}")
    return actual


def load_items(parquet, per_task, tasks):
    import pyarrow.parquet as pq

    parquet_sha256(parquet)
    rows = pq.read_table(parquet).to_pylist()
    items = []
    for task in tasks:
        for i, row in enumerate([row for row in rows if row["task"] == task][:per_task]):
            row["i"] = i
            items.append(row)
    return items


