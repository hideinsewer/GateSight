"""Default locations, relative to the repository root (the environment variables override them), and the
result-file writer shared by the evaluators."""

import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
MODELS = Path(os.environ.get("KVC_MODELS", REPO / "models"))
DATA = Path(os.environ.get("KVC_DATA_DIR", REPO / "data"))
RESULTS = Path(os.environ.get("KVC_RESULTS", REPO / "results"))


def recorded(path):
    """A path as written into result files: relative to the repository root when inside it."""
    if path is None:
        return None
    path = Path(os.path.abspath(path))
    return str(path.relative_to(REPO)) if path.is_relative_to(REPO) else str(path)


def artifact_state(**paths):
    """Record paths and contents so replaced artifacts cannot reuse old results."""
    return {
        name: None if path is None else {
            "path": recorded(path),
            "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
        }
        for name, path in paths.items()
    }


def save_json(path, payload):
    """Write a result file atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
