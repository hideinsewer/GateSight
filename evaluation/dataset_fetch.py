"""Download, verify and load the pinned SCBench evaluation data."""

import hashlib
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

from paths import DATA


SCBENCH_REPO_ID = "microsoft/SCBench"
SCBENCH_REVISION = "283310bb8c5ba6909dd9a6b1be087d2937f76f6d"
SCBENCH_FILENAME = "test-00000-of-00001.parquet"
SCBENCH_FILES = {
    "scbench_kv": (
        18_278_186,
        "d1d2d29a6679732e9d51444f43a7ae9d211eea3d7596e3301019218cd2740ed0",
    ),
    "scbench_prefix_suffix": (
        16_417_345,
        "21a09083667ff1e6a802626b88ae56c48072abc9a270a7881ea61f527ed62865",
    ),
    "scbench_vt": (
        2_160_077,
        "061e8b032e6f08b8e488617bb35eb87f96c7392b9c332905697cdeeaada83c7f",
    ),
    "scbench_repoqa": (
        4_427_455,
        "dce1a8bacd1ffc6adcfe54d82db2be03fe5df3c091fc841c0c1aa5c340479436",
    ),
    "scbench_qa_eng": (
        35_648_660,
        "2e14868394702c05f228523c2e58d09689698f5e043ff8e9a641b3ed4e9d8534",
    ),
    "scbench_qa_chn": (
        115_936_454,
        "6624dce9ac83359255e1a39cafb22cbe303b884681466baa8f62e24a9c8a9c2b",
    ),
    "scbench_choice_eng": (
        28_590_613,
        "fe2fb1fe5d00d76477f826fc7c8c0c8d81595848125c715293393e7ad71c89b0",
    ),
    "scbench_many_shot": (
        99_406,
        "d71cf40655ba9b81a837833f57abe782dc4eba95496ade4bd3641f214e25377c",
    ),
    "scbench_summary": (
        14_245_669,
        "c22343533e3917a60857b9e9dab88c1b84a6cc8c0558464d37c4b6a9cf5dd8df",
    ),
    "scbench_mf": (
        3_766_479,
        "87598e9495b25f95782f4d155bba4677b09881fc2475c2f4cd57c5eef4bcf5b3",
    ),
    "scbench_summary_with_needles": (
        14_233_691,
        "f7240ae7fb16c088de20b103b75d76ec1ab9746b78012a6c25243e64658bf736",
    ),
    "scbench_repoqa_and_kv": (
        8_583_589,
        "8b8235ec39a1f7a84e4633fe28e78e806d0c8b73ba6a299014f9ffac242fce86",
    ),
}

def verify_dataset(path, size, sha256) -> Path:
    """Verify one dataset file and return its path."""
    path = Path(path)
    if not path.is_file():
        raise RuntimeError(
            f"dataset verification failed for {path}: "
            f"expected size={size} sha256={sha256}; "
            "actual size=missing sha256=missing"
        )
    actual_size = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if (actual_size, actual_sha256) != (size, sha256):
        raise RuntimeError(
            f"dataset verification failed for {path}: "
            f"expected size={size} sha256={sha256}; "
            f"actual size={actual_size} sha256={actual_sha256}"
        )
    return path


def _ensure_dataset(name, data_dir, repo_id, revision, filename, size, sha256, verify=False) -> Path:
    data_dir = Path(data_dir)
    path = data_dir / filename
    if path.is_file() and path.stat().st_size == size:
        return verify_dataset(path, size, sha256) if verify else path
    if path.exists() or path.is_symlink():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"dataset {name} missing under {data_dir}: downloading {repo_id}@{revision[:8]}",
          file=sys.stderr, flush=True)
    hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset", revision=revision,
                    local_dir=data_dir)
    try:
        return verify_dataset(path, size, sha256)
    except RuntimeError:
        path.unlink(missing_ok=True)
        raise


def ensure_scbench_task(task, data_dir=DATA, verify=False) -> Path:
    """Ensure one pinned SCBench task exists below the data root."""
    try:
        size, sha256 = SCBENCH_FILES[task]
    except KeyError:
        raise ValueError(f"unknown SCBench task: {task}") from None
    return _ensure_dataset(
        task,
        Path(data_dir) / "scbench",
        SCBENCH_REPO_ID,
        SCBENCH_REVISION,
        f"{task}/{SCBENCH_FILENAME}",
        size,
        sha256,
        verify,
    )


def load_scbench(task, n=0, data_dir=DATA):
    """Rows of one SCBench task (all rows when n == 0), downloading the file when missing."""
    import pyarrow.parquet as pq

    table = pq.read_table(ensure_scbench_task(task, data_dir))
    return (table if n == 0 else table.slice(0, n)).to_pylist()
