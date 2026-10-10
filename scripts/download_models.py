#!/usr/bin/env python3
"""Download the two base checkpoints at their pinned revisions and verify every file.

usage: python scripts/download_models.py [--model 27b|flashnext|all] [--root models] [--verify-only]
Files are checked against models/manifests/<name>.SHA256SUMS.
"""

import argparse
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MODELS = {
    "27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"),
    "flashnext": ("Qwen/Qwen3.8-Flash-Next-FP8", "236dfdf285828023ca3bcd3f37366c58a3469b13"),
}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(directory, manifest):
    bad = []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, name = line.split(maxsplit=1)
        path = directory / name.removeprefix("./")
        if not path.is_file() or sha256(path) != expected:
            bad.append(name)
    return bad


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=(*MODELS, "all"), default="all")
    parser.add_argument("--root", type=Path, default=REPO / "models")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    for key in MODELS if args.model == "all" else (args.model,):
        repo_id, revision = MODELS[key]
        name = repo_id.split("/")[1]
        directory = args.root / name
        if not args.verify_only:
            from huggingface_hub import snapshot_download

            snapshot_download(repo_id=repo_id, revision=revision, local_dir=directory)
        bad = verify(directory, REPO / "models/manifests" / f"{name}.SHA256SUMS")
        if bad:
            raise SystemExit(f"{name}: {len(bad)} file(s) missing or with a wrong sha256: {bad[:5]}")
        print(f"{name}@{revision[:8]}: all files verified in {directory}")


if __name__ == "__main__":
    main()
