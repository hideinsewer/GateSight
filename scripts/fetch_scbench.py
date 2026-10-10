#!/usr/bin/env python3
"""Download and verify all twelve pinned SCBench parquet files."""

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "evaluation"))
from dataset_fetch import SCBENCH_FILES, SCBENCH_REVISION, ensure_scbench_task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data")
    args = parser.parse_args()

    for task, (size, digest) in SCBENCH_FILES.items():
        path = ensure_scbench_task(task, args.data_dir, verify=True)
        print(f"OK size={size} sha256={digest} {path}")
    print(f"SCBench revision={SCBENCH_REVISION}")


if __name__ == "__main__":
    main()
