"""SCBench scoring rules shared by both evaluators.

Portions copyright Microsoft 2024, licensed under the MIT License.
"""

import re
import statistics
import string
from collections import Counter, defaultdict


def normalize_answer(text):
    """Lower text and remove punctuation, articles, and extra whitespace."""
    text = text.lower()
    text = "".join(character for character in text if character not in string.punctuation)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def normalize_zh_answer(text):
    """Lower Chinese text and remove punctuation and whitespace."""
    chinese_punctuation = (
        "！？｡。＂＃＄％＆＇（）＊＋，－／：；＜＝＞＠［＼］＾＿｀｛｜｝～｟｠｢｣､、〃》"
        "「」『』【】〔〕〖〗〘〙〚〛〜〝〞〟〰〾〿–—‘’‛“”„‟…‧﹏."
    )
    punctuation = set(string.punctuation + chinese_punctuation)
    return "".join(character for character in text.lower() if character not in punctuation and not character.isspace())


def f1(prediction, ground_truth):
    """Return F1, precision, and recall for token sequences."""
    common = Counter(prediction) & Counter(ground_truth)
    same = sum(common.values())
    if same == 0:
        return 0.0, 0.0, 0.0
    precision = same / len(prediction)
    recall = same / len(ground_truth)
    return 2 * precision * recall / (precision + recall), precision, recall


def qa_f1_zh(prediction, labels):
    """Return maximum character-level F1 over whole Chinese reference answers."""
    if isinstance(labels, str):
        labels = [labels]
    return max(
        (
            f1(
                list(normalize_zh_answer(prediction)),
                list(normalize_zh_answer(label)),
            )[0]
            for label in labels
        ),
        default=0.0,
    )


def first_int_match(prediction):
    """Return the first non-empty run of digits, or an empty string."""
    return next((item for item in re.split("[^0-9]", prediction) if item), "")


def kv(prediction, label):
    return float(label in prediction)


def passkey(prediction, label):
    if isinstance(label, list):
        label = label[0]
    return float(label == first_int_match(prediction))


def math_find(prediction, label):
    if isinstance(label, list):
        label = label[0]
    match = re.search(r"\d+\.\d+|\d+", prediction)
    if match is None:
        return 0.0
    value = match.group(0).strip()
    if isinstance(label, int):
        return float(int(float(value)) == label)
    if isinstance(label, float):
        return float(float(value) == label)
    raise TypeError(f"Expected int or float, got {type(label)}")


def longdialogue(prediction, labels):
    prediction = prediction.strip().upper()
    return float(any(label.upper() in prediction for label in labels))


SCORING_VERSION = "scbench-local-v2"
# Never treat the B in "Based", C in "Clearly", or the article A as an option.
_CHOICE_LETTER = r"(?-i:([ABCD]))(?=\)(?:\s|[.:;,!?]|$)|[.:;,!?]|\s*$)"


def extract_choice_letter(prediction):
    """Extract an explicit option, without consulting the correct answer.

    Conflicting explicit answers are unresolved. A bare letter in running
    prose is not enough. Formatting markup is ignored, not arbitrary text.
    """
    text = re.sub(r"[*_`]", "", prediction).strip()
    # Conservative: alternatives/negations are not a unique commitment.
    if re.search(r"\b(?:not|either|or)\s*\(?[ABCD]\b|\b[ABCD]\)?\s+or\b", text):
        return None
    explicit = re.findall(
        r"\b(?:final\s+)?(?:answer|option|choice)\s*(?:is\s*)?[:=]?\s*\(?"
        + _CHOICE_LETTER, text, flags=re.IGNORECASE,
    )
    # Include the leading option in conflict detection, too.
    match = re.match(r"^\(?([ABCD])(?:\)|[.:])(?:\s|$)", text, re.IGNORECASE)
    if match:
        explicit.append(match.group(1))
    declarations = re.findall(
        r"\b(?:final\s+)?(?:answer|option|choice)\s*(?:is\s*)?[:=]\s*|"
        r"\b(?:answer|option|choice)\s+is\s+", text, re.IGNORECASE,
    )
    # Mixed textual/letter declarations cannot be reconciled without all options.
    letter_declarations = len(explicit) - bool(match)
    if (len(declarations) > 1 or match) and len(declarations) > letter_declarations:
        return None
    if explicit:
        unique = {x.upper() for x in explicit}
        return next(iter(unique)) if len(unique) == 1 else None
    if re.fullmatch(r"\(?[ABCD]\)?[.!]?", text, re.IGNORECASE):
        return text.lstrip("(")[0].upper()
    return None


def choice(prediction, labels):
    """Conservative option scoring; unresolved prose scores zero.

    Exact answer text and answer-prefixed text remain supported. No free
    substring match against the gold answer is used: that would reward
    merely mentioning a correct option in a discussion of alternatives.
    """
    labels = [labels] if isinstance(labels, str) else labels
    prediction = re.sub(r"[*_`]", "", prediction).strip()
    if not prediction:
        return 0.0
    if re.search(r"\b(?:not|either|or)\s*\(?[ABCD]\b|\b[ABCD]\)?\s+or\b", prediction):
        return 0.0
    letter = extract_choice_letter(prediction)
    if letter is not None:
        return float(letter in labels)
    if re.match(r"^\(?([ABCD])(?:\)|[.:])(?:\s|$)", prediction, re.IGNORECASE):
        return 0.0  # An unresolved leading option must not fall through to gold text.
    if prediction in labels:
        return 1.0
    # Conflicting option declarations must not fall through to text scoring.
    if re.search(r"\b(?:answer|option|choice)\s*(?:is\s*)?[:=]?\s*\(?"
                 + _CHOICE_LETTER, prediction, re.IGNORECASE):
        return 0.0
    match = re.search(
        r"\b(?:final\s+)?(?:answer|option|choice)\s*(?:is\s*)?[:=]\s*(.+)",
        prediction, re.IGNORECASE,
    )
    if not match:
        match = re.search(r"\b(?:answer|option|choice)\s+is\s+(.+)",
                          prediction, re.IGNORECASE)
    if match:
        # Multiple textual declarations are ambiguous; never select by gold.
        declarations = re.findall(
            r"\b(?:final\s+)?(?:answer|option|choice)\s*(?:is\s*)?[:=]|"
            r"\b(?:answer|option|choice)\s+is\s+",
            prediction, re.IGNORECASE,
        )
        if len(declarations) != 1:
            return 0.0
        answer = match.group(1).strip().strip('"\'')
        return float(any(
            answer == label or (
                len(label) > 1 and answer.startswith(label)
                and answer[len(label):len(label) + 1] in (".", ",", ";", "!", "\n")
            ) for label in labels
        ))
    return 0.0


def rouge_lsum(prediction, label):
    from rouge_score import rouge_scorer

    return rouge_scorer.RougeScorer(
        ["rougeLsum"], use_stemmer=False
    ).score(target=label, prediction=prediction)["rougeLsum"].fmeasure


def string_match_all(prediction, labels):
    score = sum(label.lower() in prediction.lower() for label in labels) / len(labels)
    return round(score, 2)


def score_turn(prediction, label, task, turn_task=None, needles=None):
    """Score one SCBench query, dispatching mixed tasks by their turn task."""
    effective_task = turn_task or task
    if effective_task in ("scbench_kv", "scbench_prefix_suffix"):
        return kv(prediction, label)
    if effective_task == "scbench_choice_eng":
        return choice(prediction, label)
    if effective_task in ("scbench_qa_eng", "scbench_many_shot"):
        return longdialogue(prediction, label)
    if effective_task == "scbench_qa_chn":
        return qa_f1_zh(prediction, label)
    if effective_task == "scbench_mf":
        return math_find(prediction, label)
    if effective_task == "scbench_summary":
        return rouge_lsum(prediction, label)
    if effective_task == "scbench_vt":
        return string_match_all(prediction, label)
    if effective_task == "scbench_passkey":
        return passkey(prediction, label)
    if effective_task == "scbench_repoqa":
        from scbench_repoqa import score_repoqa

        if needles is None:
            raise ValueError("RepoQA scoring requires repository needles")
        return score_repoqa(
            prediction,
            needles["name"],
            needles["lang"],
            needles["functions"],
        )
    raise ValueError(f"unknown SCBench scoring task: {effective_task}")


def score_one(prediction, label, task, turn_task=None, needles=None):
    """Score one row for SCBench or supplementary benchmarks."""
    if task in ("gsm8k", "gsm8k_kvzip", "squad", "needle", "aime24", "aime25"):
        from extra_benchmarks import score_extra

        return score_extra(prediction, label, task)
    return score_turn(prediction, label, task, turn_task, needles)


def score_lenient(prediction, label, task, turn_task=None, needles=None):
    """Strict score, plus the quote-stripped variant used only for ``scbench_qa_eng``.

    English QA labels carry literal quotes in the dataset, so the two columns differ by
    design. Keep them separate: never report the lenient value as the strict one.
    """
    if task != "scbench_qa_eng":
        return score_one(prediction, label, task, turn_task, needles)
    strip = lambda x: str(x).strip().strip('"').strip("\u201c\u201d").strip()
    return score_one(strip(prediction), [strip(x) for x in label], task, turn_task, needles)


def score_summary(values, task):
    """Aggregate scored rows into one arm's summary block."""
    summary = {"mean_score": statistics.fmean(row["score"] for row in values)}
    if task in ("gsm8k", "gsm8k_kvzip", "squad", "needle", "aime24", "aime25"):
        from extra_benchmarks import extra_breakdowns

        summary.update(extra_breakdowns(values, task))
    if task in ("scbench_summary_with_needles", "scbench_repoqa_and_kv"):
        grouped = defaultdict(list)
        for row in values:
            grouped[row.get("turn_task")].append(row["score"])
        subtask_means = {
            name: statistics.fmean(scores)
            for name, scores in grouped.items()
            if name is not None
        }
        if subtask_means:
            summary["mean_score"] = statistics.fmean(subtask_means.values())
            summary["mean_score_by_subtask"] = subtask_means
    return summary
