"""Context-length limits derived from the model checkpoint itself."""

import json
from pathlib import Path

GENERATION_RESERVE = 2048  # tokens kept free for the question and the answer


def model_max_positions(model_dir):
    """Return max_position_embeddings from the checkpoint's config.json."""
    config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    for section in (config.get("text_config") or {}, config):
        value = section.get("max_position_embeddings")
        if value:
            return int(value)
    raise ValueError(f"max_position_embeddings not found in {model_dir}/config.json")


def default_max_input(model_dir, reserve=GENERATION_RESERVE):
    """Largest context the evaluators accept: the model limit minus the reserve."""
    return model_max_positions(model_dir) - reserve
