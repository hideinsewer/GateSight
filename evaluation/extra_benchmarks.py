"""CPU-only supplementary benchmark adapters for session and decoding KV evaluation.

Supports:
- ``gsm8k``: legacy zero-shot full-question prefix protocol
- ``gsm8k_kvzip``: KVzip (NeurIPS'25) sentence-split CoT protocol (setup sentences >= 72 tokens
  prefilled and compressed before the final question sentence is asked)
- ``squad``: KVzip (NeurIPS'25) shared-passage multi-query SQuAD v1.1 protocol (all QA pairs per
  unique passage grouped under one prefilled parent session)
- ``needle``: deterministic synthetic single-passkey Needle-in-a-Haystack grid
- ``aime24`` / ``aime25``: FastKVzip / R-KV / TriAttention decoding-stage long-CoT math benchmark helpers and scorer

These are supplementary tasks, not SCBench tasks. No torch/vLLM imports here.
"""
import base64
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
import urllib.request
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path

from paths import DATA

EXTRA_TASKS = ("gsm8k", "gsm8k_kvzip", "squad", "needle")
ALL_EXTRA_SCORED_TASKS = (*EXTRA_TASKS, "aime24", "aime25")

GSM8K_REVISION = "3101c7d5072418e28b9008a6636bde82a006892c"
GSM8K_URL = (
    "https://raw.githubusercontent.com/openai/grade-school-math/"
    + GSM8K_REVISION + "/grade_school_math/data/test.jsonl"
)
GSM8K_API_URL = (
    "https://api.github.com/repos/openai/grade-school-math/contents/"
    "grade_school_math/data/test.jsonl?ref=" + GSM8K_REVISION
)
GSM8K_SIZE = 749738
GSM8K_SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json"
SQUAD_SIZE = 30288272
SQUAD_SHA256 = "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
SQUAD_MAX_NEW = 64
SQUAD_DEFAULT_CONTEXTS = 100

GSM8K_KVZIP_MIN_TOKENS = 72
GSM8K_KVZIP_DEFAULT_CONTEXTS = 100

AIME24_URL = "https://raw.githubusercontent.com/Janghyun1230/FastKVzip/main/math/data/aime24.jsonl"
AIME24_SIZE = 156944
AIME24_SHA256 = "af2b8bd2aa911b6333ad0df32f3ca05c7ae8ed10f1731f4372c8ae26990bf7ac"

AIME25_REVISION = "a6ad95f611d72cf628a80b58bd0432ef6638f958"
AIME25_PARTS = (
    ("aime2025-I.jsonl", 5764, "b91b3c96f05d9635d2a0692b124ebe023c1ff59cb19c074275e6c4b349d0659e"),
    ("aime2025-II.jsonl", 6285, "16a2dcfbbf9db1b11f8a69a3ba5e4cac73e3641b19a37e2307e9c12240bbed5e"),
)
AIME25_SIZE = 12049
AIME25_SHA256 = "dee94372847a43a5eb6b0a439047efa82f3804db221a55dc640053425315dd4b"

NEEDLE_MAX_NEW = 64
PROTOCOL_VERSION = "extra-session-v1"
KVZIP_EXTRA_PROTOCOL_VERSION = "kvzip-aligned-v1"
DEFAULT_HAYSTACK = (
    "The morning light fell across the quiet garden. "
    "A visitor walked along the path and admired the flowers. "
    "The library opened its doors beside the old courtyard. "
    "People gathered to discuss books, weather, and their daily work. "
    "Leaves moved gently in the wind near the river. "
    "In the evening the town grew peaceful and the windows glowed.\n"
)
_NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)(?:[eE][+-]?\d+)?"
_LEXICAL_TOKENS = re.compile(r"\d|[A-Za-z]+(?:'[A-Za-z]+)?|[^\w\s]")
_MARKER = "[GATESIGHT_EXTRA_SPLIT]"


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _download_verified(path, url, expected_size, expected_sha256, label, fallback_api_url=None):
    def verify(data):
        if len(data) != expected_size or sha256_bytes(data) != expected_sha256:
            raise ValueError(f"{label} checksum/size mismatch: {path}")

    if path.is_file():
        verify(path.read_bytes())
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "gatesight-evaluation"})
        with urllib.request.urlopen(req, timeout=60) as response:
            data = response.read()
    except OSError as primary_exc:
        if not fallback_api_url:
            raise RuntimeError(
                f"Cannot download pinned {label} from {url}; place the verified file at {path}"
            ) from primary_exc
        request = urllib.request.Request(
            fallback_api_url,
            headers={"User-Agent": "gatesight-evaluation", "Accept": "application/vnd.github+json"},
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                payload = json.load(response)
            if not isinstance(payload, dict) or payload.get("encoding") != "base64":
                raise ValueError("GitHub API did not return base64 file content")
            data = base64.b64decode("".join(payload["content"].split()), validate=True)
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise RuntimeError(
                f"Cannot download pinned {label} from raw GitHub or the official API; "
                f"use the network-enabled download host and place the file at {path}"
            ) from exc
    verify(data)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def ensure_gsm8k(data_dir=DATA):
    """Download the pinned official GSM8K test JSONL; verify existing files too."""
    return _download_verified(
        Path(data_dir) / "gsm8k" / "test.jsonl",
        GSM8K_URL, GSM8K_SIZE, GSM8K_SHA256, "GSM8K",
        fallback_api_url=GSM8K_API_URL,
    )


def ensure_squad(data_dir=DATA):
    """Download the pinned official SQuAD v1.1 train JSON; verify existing files too."""
    return _download_verified(
        Path(data_dir) / "squad" / "train-v1.1.json",
        SQUAD_URL, SQUAD_SIZE, SQUAD_SHA256, "SQuAD",
    )


def ensure_aime24(data_dir=DATA):
    """Download the pinned AIME 2024 JSONL; verify existing files too."""
    return _download_verified(
        Path(data_dir) / "aime24" / "test.jsonl",
        AIME24_URL, AIME24_SIZE, AIME24_SHA256, "AIME24",
    )


def ensure_aime25(data_dir=DATA):
    """Download and verify the pinned 30-problem AIME 2025 JSONL (I + II); verify existing files too."""
    path = Path(data_dir) / "aime25" / "test.jsonl"
    if path.is_file():
        raw = path.read_bytes()
        if len(raw) != AIME25_SIZE or sha256_bytes(raw) != AIME25_SHA256:
            raise ValueError(f"AIME25 checksum/size mismatch: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    for filename, exp_size, exp_sha in AIME25_PARTS:
        part_bytes = None
        last_exc = None
        for host in ("https://huggingface.co", "https://hf-mirror.com"):
            url = f"{host}/datasets/opencompass/AIME2025/resolve/{AIME25_REVISION}/{filename}"
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "gatesight-evaluation"})
                with urllib.request.urlopen(req, timeout=60) as response:
                    data = response.read()
                if len(data) != exp_size or sha256_bytes(data) != exp_sha:
                    raise ValueError(f"AIME25 part {filename} checksum/size mismatch from {host}")
                part_bytes = data
                break
            except (OSError, ValueError) as exc:
                last_exc = exc
        if part_bytes is None:
            raise RuntimeError(f"Cannot download pinned AIME25 part {filename}; place verified file at {path}") from last_exc
        chunks.append(part_bytes)
    combined = b"".join(chunks)
    if len(combined) != AIME25_SIZE or sha256_bytes(combined) != AIME25_SHA256:
        raise ValueError("Combined AIME25 checksum/size mismatch")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(combined)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return path


def add_extra_arguments(parser):
    parser.add_argument("--gsm8k-file", help="offline JSONL/JSON with question and answer (#### number)")
    parser.add_argument("--gsm8k-max-new-tokens", type=int, default=1024)
    parser.add_argument("--gsm8k-min-context-tokens", type=int, default=GSM8K_KVZIP_MIN_TOKENS,
                        help="minimum lexical token count for gsm8k_kvzip setup context (KVzip default: 72)")
    parser.add_argument("--squad-file", help="offline SQuAD v1.1 JSON or JSONL of {context, questions, answers}")
    parser.add_argument("--squad-max-new-tokens", type=int, default=SQUAD_MAX_NEW)
    parser.add_argument("--needle-lengths", type=int, nargs="+", default=[4096, 16384, 65536, 131072],
                        help="total parent tokens, including protected prefix; multiples of four")
    parser.add_argument("--needle-depths", type=float, nargs="+", default=[0, 25, 50, 75, 100],
                        help="insertion depth in the unprotected haystack, percent")
    parser.add_argument("--needle-repeats", type=int, default=3)
    parser.add_argument("--needle-seed", type=int, default=0)
    parser.add_argument("--needle-haystack", help="UTF-8 text file; default is synthetic neutral prose")


def _decimal(text):
    text = str(text).strip().replace("$", "")
    if not re.fullmatch(_NUMBER, text):
        return None
    try:
        value = Decimal(text.replace(",", ""))
        return value if value.is_finite() else None
    except InvalidOperation:
        return None


def extract_gsm8k_answer(prediction, prefer_the_answer_is=False):
    """Extract numeric answer; optionally check KVzip's 'The answer is ...' suffix first."""
    text = str(prediction).strip()
    if prefer_the_answer_is and "the answer is" in text.lower():
        tail = re.split(r"the answer is\s*[:=]?\s*", text, flags=re.IGNORECASE)[-1]
        numbers = re.findall(_NUMBER, tail)
        if numbers:
            parsed = _decimal(numbers[0])
            if parsed is not None:
                return parsed
    if "####" in text:
        final = text.rsplit("####", 1)[1].strip().splitlines()
        return _decimal(final[0].strip().rstrip(".")) if final else None
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed:
        return _decimal(boxed[-1])
    numbers = re.findall(_NUMBER, text)
    return _decimal(numbers[-1]) if numbers else None


def _extract_boxed_contents(text):
    """Extract all \\boxed{...} spans with balanced braces."""
    results = []
    idx = 0
    needle = "\\boxed{"
    while True:
        pos = text.find(needle, idx)
        if pos == -1:
            break
        start = pos + len(needle)
        depth = 1
        cur = start
        while cur < len(text) and depth > 0:
            if text[cur] == "{":
                depth += 1
            elif text[cur] == "}":
                depth -= 1
            cur += 1
        if depth == 0:
            results.append(text[start:cur - 1].strip())
        idx = cur
    return results


def extract_aime_answer(prediction):
    """Extract integer answer for AIME (0..999) from post-</think> text or \\boxed{}."""
    text = str(prediction)
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    boxed = _extract_boxed_contents(text)
    if not boxed and "</think>" in str(prediction):
        boxed = _extract_boxed_contents(str(prediction))
    candidates = list(reversed(boxed))
    if not candidates:
        match = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*([^\n.]+)", text, flags=re.IGNORECASE)
        candidates.extend(reversed(match))
    for cand in candidates:
        cleaned = cand.replace(",", "").replace("$", "").strip()
        cleaned = re.sub(r"^\\text\{([^{}]*)\}$", r"\1", cleaned).strip()
        if re.fullmatch(r"[+-]?\d+", cleaned):
            return int(cleaned)
    ints = re.findall(r"(?<![.\d])[+-]?\d+(?![.\d])", text)
    return int(ints[-1]) if ints else None


_WORD_TO_NUM = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
_WORD_NUM_RE = re.compile(r"\b(" + "|".join(_WORD_TO_NUM.keys()) + r")\b")


def _kvzip_normalize_squad(text, base_normalize):
    """KVzip metric.py normalize_answer = lower + strip punct/articles/ws + digit words 0..9."""
    return _WORD_NUM_RE.sub(lambda m: _WORD_TO_NUM[m.group()], base_normalize(str(text)))


def score_extra(prediction, label, task):
    if task in ("gsm8k", "gsm8k_kvzip"):
        predicted = extract_gsm8k_answer(prediction, prefer_the_answer_is=(task == "gsm8k_kvzip"))
        expected = _decimal(label)
        return float(predicted is not None and expected is not None and predicted == expected)
    if task == "squad":
        from scbench_metrics import normalize_answer

        pred_norm = _kvzip_normalize_squad(prediction, normalize_answer)
        if not pred_norm:
            return 0.0
        refs = [label] if isinstance(label, str) else list(label)
        return float(any(
            ref_norm and ref_norm in pred_norm
            for ref_norm in (_kvzip_normalize_squad(r, normalize_answer) for r in refs)
        ))
    if task in ("aime24", "aime25"):
        predicted = extract_aime_answer(prediction)
        expected = extract_aime_answer(str(label)) if not re.fullmatch(r"[+-]?\d+", str(label).strip()) else int(str(label).strip())
        return float(predicted is not None and expected is not None and predicted == expected)
    if task == "needle":
        # Exact passkey match: do not award a hit for a substring or a list of guesses.
        answer = str(prediction).strip().strip('`"\' .\n\t')
        return float(answer == str(label))
    raise ValueError(f"Unknown supplemental task: {task}")


def load_gsm8k(path, n=0):
    if n < 0:
        raise ValueError("n-contexts must be nonnegative")
    data = Path(path).read_bytes()
    text = data.decode("utf-8-sig")
    records = json.loads(text) if text.lstrip().startswith("[") else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if not isinstance(records, list) or not records:
        raise ValueError("GSM8K file must contain a nonempty list of question/answer records")
    examples = []
    for index, row in enumerate(records):
        if not isinstance(row, dict) or not isinstance(row.get("question"), str) or not row["question"].strip():
            raise ValueError(f"Invalid GSM8K question at row {index}")
        answer = row.get("answer")
        if not isinstance(answer, str) or "####" not in answer:
            raise ValueError(f"GSM8K answer at row {index} must end in #### <number>")
        label = _decimal(answer.rsplit("####", 1)[1])
        if label is None:
            raise ValueError(f"Invalid GSM8K numeric label at row {index}")
        # Never pass the reference reasoning or answer into the prompt.
        examples.append({"id": f"gsm8k-test-{index}", "question": row["question"].strip(),
                         "label": str(label), "metadata": {"gsm8k_index": index}})
    return (examples if n == 0 else examples[:n]), sha256_bytes(data)


def load_gsm8k_kvzip(path, n=0, min_context_tokens=GSM8K_KVZIP_MIN_TOKENS):
    """KVzip (snu-mllab/KVzip data/load.py:load_gsm) sentence-split GSM8K loader."""
    if n < 0:
        raise ValueError("n-contexts must be nonnegative")
    all_examples, digest = load_gsm8k(path, n=0)
    limit = GSM8K_KVZIP_DEFAULT_CONTEXTS if n == 0 else n
    selected = []
    for item in all_examples:
        sentences = item["question"].split(". ")
        if len(sentences) < 2:
            continue
        context = ". ".join(sentences[:-1]).strip() + "."
        query = sentences[-1].strip()
        lex_tokens = len(_LEXICAL_TOKENS.findall(context))
        if lex_tokens < min_context_tokens or not query:
            continue
        selected.append({
            "id": f"gsm8k-kvzip-{item['metadata']['gsm8k_index']}",
            "context": context,
            "query": query,
            "label": item["label"],
            "metadata": {
                "gsm8k_index": item["metadata"]["gsm8k_index"],
                "gsm8k_lexical_context_tokens": lex_tokens,
            },
        })
        if len(selected) == limit:
            break
    if not selected:
        raise ValueError(f"No GSM8K items met min_context_tokens={min_context_tokens}")
    return selected, digest


def load_squad(path, n=0):
    """KVzip (snu-mllab/KVzip data/load.py:load_squad) shared-context multi-query loader."""
    if n < 0:
        raise ValueError("n-contexts must be nonnegative")
    data_bytes = Path(path).read_bytes()
    text = data_bytes.decode("utf-8-sig")
    limit = SQUAD_DEFAULT_CONTEXTS if n == 0 else n
    pool = {}
    contexts = []
    parsed = json.loads(text) if text.lstrip().startswith(("{", "[")) else [
        json.loads(line) for line in text.splitlines() if line.strip()
    ]
    if isinstance(parsed, dict) and isinstance(parsed.get("data"), list):
        qa_stream = (
            (para.get("context"), qa.get("question"), [a["text"] for a in qa.get("answers", []) if a.get("text")])
            for article in parsed["data"]
            for para in article.get("paragraphs", [])
            for qa in para.get("qas", [])
        )
    elif isinstance(parsed, list):
        qa_stream = []
        for row in parsed:
            if not isinstance(row, dict):
                raise ValueError("Invalid SQuAD record")
            if "questions" in row and "answers" in row:
                for q, ans in zip(row["questions"], row["answers"]):
                    qa_stream.append((row.get("context"), q, [ans] if isinstance(ans, str) else list(ans)))
            else:
                ans = row.get("answers", {})
                texts = ans.get("text", []) if isinstance(ans, dict) else (
                    [ans] if isinstance(ans, str) else list(ans)
                )
                qa_stream.append((row.get("context"), row.get("question"), texts))
    else:
        raise ValueError("Unsupported SQuAD file structure")

    for ctx, question, answers in qa_stream:
        if not isinstance(ctx, str) or not ctx.strip() or not isinstance(question, str) or not question.strip() or not answers:
            raise ValueError("SQuAD entry must have non-empty context, question, and answers")
        if ctx not in pool:
            if len(contexts) == limit:
                break
            pool[ctx] = len(contexts)
            contexts.append({
                "id": f"squad-train-{len(contexts)}",
                "context": ctx,
                "questions": [question.strip()],
                "answers": [list(answers)],
                "metadata": {"squad_context_index": len(contexts)},
            })
        else:
            entry = contexts[pool[ctx]]
            entry["questions"].append(question.strip())
            entry["answers"].append(list(answers))
    if not contexts:
        raise ValueError("SQuAD file contained no valid contexts")
    return contexts, sha256_bytes(data_bytes)


def load_aime(path, n=0, task="aime24"):
    """Load AIME problems (30 items) for decoding-intensive CoT evaluation."""
    if n < 0:
        raise ValueError("n-contexts must be nonnegative")
    label_name = task.upper()
    raw = Path(path).read_bytes()
    rows = [json.loads(line) for line in raw.decode("utf-8-sig").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{label_name} file is empty")
    examples = []
    for index, row in enumerate(rows):
        question = row.get("question") or row.get("problem")
        answer = row.get("answer")
        if not isinstance(question, str) or not question.strip() or answer is None:
            raise ValueError(f"Invalid {label_name} record at row {index}")
        parsed = extract_aime_answer(str(answer))
        if parsed is None:
            raise ValueError(f"Non-integer {label_name} answer at row {index}: {answer!r}")
        examples.append({
            "id": str(row.get("id", f"{task}-{index}")),
            "index": index,
            "question": question.strip(),
            "label": str(parsed),
        })
    return (examples if n == 0 else examples[:n]), sha256_bytes(raw)


def load_aime24(path, n=0):
    """Load AIME 2024 problems (30 items) for decoding-intensive CoT evaluation."""
    return load_aime(path, n=n, task="aime24")


def load_aime25(path, n=0):
    """Load AIME 2025 problems (30 items) for decoding-intensive CoT evaluation."""
    return load_aime(path, n=n, task="aime25")


def load_extra_examples(args, data_dir=DATA):
    """Return examples plus the complete reproducibility contract for --resume."""
    if args.n_contexts < 0:
        raise ValueError("--n-contexts must be nonnegative")
    if args.task == "gsm8k":
        if not 0 < args.gsm8k_max_new_tokens < 2048:
            raise ValueError("--gsm8k-max-new-tokens must be between 1 and 2047")
        path = Path(args.gsm8k_file) if args.gsm8k_file else ensure_gsm8k(data_dir)
        examples, digest = load_gsm8k(path, args.n_contexts)
        for example in examples:
            example["max_new_tokens"] = args.gsm8k_max_new_tokens
        return examples, {
            "protocol": PROTOCOL_VERSION,
            "dataset": "local" if args.gsm8k_file else "openai/grade-school-math:test",
            "revision": None if args.gsm8k_file else GSM8K_REVISION,
            "sha256": digest, "max_new_tokens": args.gsm8k_max_new_tokens,
            "prompt": "zero-shot-cot; question-in-compressed-parent",
            "metric": "numeric-exact-match; #### then boxed then last-number",
        }
    if args.task == "gsm8k_kvzip":
        if not 0 < args.gsm8k_max_new_tokens < 2048:
            raise ValueError("--gsm8k-max-new-tokens must be between 1 and 2047")
        min_toks = getattr(args, "gsm8k_min_context_tokens", GSM8K_KVZIP_MIN_TOKENS)
        path = Path(args.gsm8k_file) if args.gsm8k_file else ensure_gsm8k(data_dir)
        examples, digest = load_gsm8k_kvzip(path, args.n_contexts, min_context_tokens=min_toks)
        for example in examples:
            example["max_new_tokens"] = args.gsm8k_max_new_tokens
        return examples, {
            "protocol": KVZIP_EXTRA_PROTOCOL_VERSION,
            "dataset": "local" if args.gsm8k_file else "openai/grade-school-math:test",
            "revision": None if args.gsm8k_file else GSM8K_REVISION,
            "sha256": digest,
            "min_context_tokens": min_toks,
            "n_loaded": len(examples),
            "max_new_tokens": args.gsm8k_max_new_tokens,
            "prompt": "kvzip-sentence-split; setup-in-parent; final-question-in-child-cot",
            "metric": "numeric-exact-match; 'The answer is' then #### then boxed then last-number",
        }
    if args.task == "squad":
        squad_max_new = getattr(args, "squad_max_new_tokens", SQUAD_MAX_NEW)
        if not 0 < squad_max_new < 2048:
            raise ValueError("--squad-max-new-tokens must be between 1 and 2047")
        squad_file = getattr(args, "squad_file", None)
        path = Path(squad_file) if squad_file else ensure_squad(data_dir)
        examples, digest = load_squad(path, args.n_contexts)
        for example in examples:
            example["max_new_tokens"] = squad_max_new
        return examples, {
            "protocol": KVZIP_EXTRA_PROTOCOL_VERSION,
            "dataset": "local" if squad_file else "rajpurkar/squad:train-v1.1",
            "sha256": digest,
            "n_loaded": len(examples),
            "max_new_tokens": squad_max_new,
            "prompt": "kvzip-shared-passage-multi-query; Q: <question>",
            "metric": "kvzip-normalized-include-match",
        }
    if args.task != "needle":
        raise ValueError(f"Unknown supplemental task: {args.task}")
    lengths, depths = args.needle_lengths, args.needle_depths
    if (not lengths or len(set(lengths)) != len(lengths)
            or any(n < 128 or n % 4 or n > args.max_input for n in lengths)):
        raise ValueError("--needle-lengths must be unique multiples of 4 in [128, max-input]; no truncation")
    if (not depths or len(set(depths)) != len(depths)
            or any(not math.isfinite(d) or not 0 <= d <= 100 for d in depths)):
        raise ValueError("--needle-depths must be unique finite percentages in [0, 100]")
    if args.needle_repeats <= 0:
        raise ValueError("--needle-repeats must be positive")
    haystack = Path(args.needle_haystack).read_text(encoding="utf-8") if args.needle_haystack else DEFAULT_HAYSTACK
    if not haystack.strip():
        raise ValueError("Needle haystack must not be empty")
    examples = []
    for length in lengths:
        for depth in depths:
            for repeat in range(args.needle_repeats):
                digest = sha256_bytes(f"needle:{args.needle_seed}:{repeat}".encode())
                passkey = "K" + digest[:15].upper()
                if passkey in haystack:
                    raise ValueError("Needle passkey already occurs in the haystack")
                examples.append({
                    "id": f"needle-{length}-{depth:g}-{repeat}",
                    "haystack": haystack, "label": passkey, "offset": int(digest[16:24], 16),
                    "max_new_tokens": NEEDLE_MAX_NEW,
                    "metadata": {"needle_context_length": length, "needle_depth_percent": depth,
                                 "needle_repeat": repeat},
                })
    if args.n_contexts:
        examples = examples[:args.n_contexts]
    return examples, {
        "protocol": PROTOCOL_VERSION, "generator": "single-passkey-v1",
        "lengths": lengths, "depths": depths, "repeats": args.needle_repeats,
        "seed": args.needle_seed, "haystack": "local-text" if args.needle_haystack else "synthetic-prose-v1",
        "haystack_sha256": sha256_bytes(haystack.encode()), "max_new_tokens": NEEDLE_MAX_NEW,
        "metric": "exact-passkey", "length_unit": "parent-tokens-including-protected-prefix",
        "depth_unit": "percent-of-haystack-after-protected-prefix",
    }


def _encode(tok, text):
    return list(tok(text, add_special_tokens=False).input_ids)


def _chat_parts(tok):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": _MARKER}], add_generation_prompt=True,
        tokenize=False, enable_thinking=False,
    )
    if rendered.count(_MARKER) != 1:
        raise ValueError("Chat template must preserve the prompt split marker exactly once")
    return rendered.split(_MARKER)


def prepare_extra_example(example, task, tok, max_input, block_size=1):
    """Prepare tokens directly; never middle-truncate GSM8K, SQuAD, or an inserted needle.

    Padding is appended, not dropped, for Flash-Next's four-token blocks.
    Separately encoded prefix/body/query pieces define this protocol explicitly.
    """
    if task not in EXTRA_TASKS or block_size not in (1, 4):
        raise ValueError("Invalid supplemental task or block size")
    prefix, suffix = _chat_parts(tok)
    if task == "gsm8k":
        instruction = "Solve the following math problem.\n\n"
    elif task == "gsm8k_kvzip":
        instruction = "Read the following problem context carefully.\n\n"
    elif task == "squad":
        instruction = "Read the following passage carefully.\n\n"
    else:
        instruction = "Read the text and remember the secret passkey.\n\n"
    protected = _encode(tok, prefix + instruction)
    if len(protected) > 256:
        raise ValueError("Supplemental task protected instruction exceeds 256 tokens")
    padding = _encode(tok, "\n")
    if not padding:
        raise ValueError("Tokenizer must encode a newline")
    while len(protected) % block_size:
        protected.append(padding[0])
    prot = len(protected)
    max_new = example["max_new_tokens"]

    if task == "gsm8k":
        ctx_ids = protected + _encode(tok, example["question"])
        while len(ctx_ids) % block_size:
            ctx_ids.append(padding[0])
        queries_and_labels = [("\n\nSolve step by step. End your answer with #### <number>.", example["label"])]
    elif task == "gsm8k_kvzip":
        ctx_ids = protected + _encode(tok, example["context"])
        while len(ctx_ids) % block_size:
            ctx_ids.append(padding[0])
        q_text = (
            "\n\nReason and answer the question. You must say the answer in the last sentence "
            "beginning with 'The answer is'. Q: " + example["query"]
        )
        queries_and_labels = [(q_text, example["label"])]
    elif task == "squad":
        ctx_ids = protected + _encode(tok, example["context"])
        while len(ctx_ids) % block_size:
            ctx_ids.append(padding[0])
        queries_and_labels = [
            ("\n\nQ: " + q, ans_list)
            for q, ans_list in zip(example["questions"], example["answers"])
        ]
    else:
        meta = example["metadata"]
        needle = _encode(tok, "\nThe secret passkey is " + example["label"] + ".\n")
        available = meta["needle_context_length"] - prot - len(needle)
        if available < 1:
            raise ValueError("Needle context length must fit the instruction, needle, and haystack")
        hay_ids = _encode(tok, example["haystack"])
        if not hay_ids:
            raise ValueError("Haystack has no tokens")
        offset = example["offset"] % len(hay_ids)
        repeated = hay_ids * ((available + offset + len(hay_ids) - 1) // len(hay_ids))
        filler = repeated[offset:offset + available]
        insertion = int(available * meta["needle_depth_percent"] / 100)
        ctx_ids = protected + filler[:insertion] + needle + filler[insertion:]
        meta.update({"needle_token_start": prot + insertion,
                     "needle_token_end": prot + insertion + len(needle),
                     "needle_haystack_tokens": available,
                     "needle_actual_depth_percent": 100 * insertion / available})
        if len(ctx_ids) != meta["needle_context_length"] or len(ctx_ids) % block_size:
            raise ValueError("Needle token-length/block alignment mismatch")
        queries_and_labels = [("\n\nWhat is the secret passkey? Reply with only the passkey.", example["label"])]

    if len(ctx_ids) > max_input:
        raise ValueError(f"{task} context has {len(ctx_ids)} tokens, exceeds --max-input {max_input}; refusing to truncate")
    query_data = []
    for query, label in queries_and_labels:
        query_ids = _encode(tok, query + suffix)
        if len(query_ids) + max_new > 2048:
            raise ValueError("Query plus generation exceeds the evaluator's 2048-token reserve")
        query_data.append((query_ids, label, None, max_new, None))
    return ctx_ids, query_data, prot


def extra_breakdowns(rows, task):
    if task == "squad":
        from scbench_metrics import f1, normalize_answer

        f1_scores = []
        for row in rows:
            pred_tokens = _kvzip_normalize_squad(row.get("prediction", ""), normalize_answer).split()
            refs = row.get("ground_truth", [])
            refs = [refs] if isinstance(refs, str) else list(refs)
            best_f1 = max(
                (f1(pred_tokens, _kvzip_normalize_squad(r, normalize_answer).split())[0] for r in refs),
                default=0.0,
            )
            f1_scores.append(best_f1)
        return {"mean_squad_f1": statistics.fmean(f1_scores)} if f1_scores else {}
    if task != "needle":
        return {}
    lengths, depths, grid = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in rows:
        length, depth = row["needle_context_length"], row["needle_depth_percent"]
        lengths[str(length)].append(row["score"])
        depths[f"{depth:g}"].append(row["score"])
        grid[length, depth].append(row["score"])
    return {
        "accuracy_by_context_length": {key: statistics.fmean(values) for key, values in lengths.items()},
        "accuracy_by_depth_percent": {key: statistics.fmean(values) for key, values in depths.items()},
        "accuracy_by_length_depth": [
            {"context_length": length, "depth_percent": depth,
             "accuracy": statistics.fmean(values), "n": len(values)}
            for (length, depth), values in sorted(grid.items())
        ],
    }
