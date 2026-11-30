"""Checkpoint identity stored in Flash-Next gate tables."""

from pathlib import Path

MODEL_ID = "Qwen/Qwen3.8-Flash-Next-FP8"
REPO_NAME = "Qwen3.8-Flash-Next-FP8"
CACHE_NAME = "models--Qwen--Qwen3.8-Flash-Next-FP8"


def checkpoint_identity(model):
    if str(model) == MODEL_ID:
        return MODEL_ID
    path = Path(model)
    if path.name == REPO_NAME or CACHE_NAME in path.parts:
        return MODEL_ID
    raise ValueError(f"unsupported Flash-Next checkpoint: {model}")
