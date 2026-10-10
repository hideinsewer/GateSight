"""SCBench SCDQ task definitions.

Ported from microsoft/MInference ``scbench/eval_utils.py`` at commit
``a4eb395f949ea39e871f9bc586d683390692c6be``. Portions copyright
Microsoft 2024-2025, licensed under the MIT License.
"""

import re
from collections import defaultdict


TASKS = (
    "scbench_kv",
    "scbench_prefix_suffix",
    "scbench_vt",
    "scbench_repoqa",
    "scbench_qa_eng",
    "scbench_qa_chn",
    "scbench_choice_eng",
    "scbench_many_shot",
    "scbench_summary",
    "scbench_mf",
    "scbench_summary_with_needles",
    "scbench_repoqa_and_kv",
)

_MAX_NEW_TOKENS = {
    "scbench_choice_eng": 40,
    "scbench_qa_eng": 40,
    "scbench_qa_chn": 40,
    "scbench_kv": 150,
    "scbench_mf": 5,
    "scbench_prefix_suffix": 150,
    "scbench_repoqa": 1024,
    "scbench_summary": 200,
    "scbench_vt": 30,
    "scbench_many_shot": 10,
    "scbench_summary_with_needles": {
        "scbench_summary": 800,
        "scbench_passkey": 15,
    },
    "scbench_repoqa_and_kv": {
        "scbench_repoqa": 1024,
        "scbench_kv": 80,
    },
}

_CONTEXT_TEMPLATES = {
    "scbench_kv": (
        "Extract the value corresponding to the specified key in the JSON "
        "object below.\n\n{context}"
    ),
    "scbench_prefix_suffix": "{context}",
    "scbench_vt": "{context}",
    "scbench_repoqa": (
        "Based on the function description and code context, please retrieve "
        "and repeat the exact described function from the code context in a "
        "code block wrapped by ```:" "\n\n{context}"
    ),
    "scbench_qa_eng": (
        "Read the book and answer the question. Be very concise in your "
        "answer.\n\n{context}"
    ),
    "scbench_qa_chn": "阅读以下书籍然后回答问题。\n\n{context}",
    "scbench_choice_eng": "Read the book and answer the question.\n\n{context}",
    "scbench_many_shot": "{context}",
    "scbench_summary": "{context}",
    "scbench_mf": "{prefix}\n\n{context}",
    "scbench_summary_with_needles": "{context}",
    "scbench_repoqa_and_kv": "{context}",
}

_QUERY_TEMPLATES = {
    "scbench_choice_eng": (
        "Question: {question}\nA. {OPTION_A}\nB. {OPTION_B}\n"
        "C. {OPTION_C}\nD. {OPTION_D}\n\nThe the correct answer is"
    ),
    "scbench_qa_eng": "Question: {question}\nAnswer:",
    "scbench_qa_chn": "问题：{question}\n答案：",
    "scbench_mf": "{prefix}\n\n{input}",
}

_MIXED_TASKS = {
    "scbench_summary_with_needles",
    "scbench_repoqa_and_kv",
}
_DELIMITER = "[SEPSEPSEP]"


def example_context_field(task):
    """Return the parquet field containing the shared context."""
    if task not in TASKS:
        raise ValueError(f"unknown SCBench task: {task}")
    return "input" if task == "scbench_vt" else "context"


def context_text(task, context):
    """Render list-valued contexts as the prompt templates do."""
    if task not in TASKS:
        raise ValueError(f"unknown SCBench task: {task}")
    if context is None or isinstance(context, str):
        return context
    return str(context)


def max_new_tokens(task, turn):
    """Return the official generation limit for one query turn."""
    value = _MAX_NEW_TOKENS[task]
    return value[turn["task"]] if isinstance(value, dict) else value


def _chat_context(tok, text):
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": text + _DELIMITER}],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    prompt, marker, _ = rendered.partition(_DELIMITER)
    assert marker
    return prompt


def _chat_query(tok, text):
    rendered = tok.apply_chat_template(
        [
            {"role": "system", "content": ""},
            {"role": "user", "content": _DELIMITER + text},
        ],
        add_generation_prompt=True,
        tokenize=False,
        enable_thinking=False,
    )
    before, marker, prompt = rendered.partition(_DELIMITER)
    assert marker and before
    return prompt


# Keep variable names within scbench_vt's generation cap.
VT_TERSE_HINT = (
    " Only output the variable names separated by commas, with no explanation."
)


def build_scdq_prompts(example, task, tok, vt_terse_hint=False):
    """Build ``[context_prompt] + query_prompts``, labels, and turn tasks.

    ``vt_terse_hint`` appends :data:`VT_TERSE_HINT` to every scbench_vt query.
    """
    if task not in TASKS:
        raise ValueError(f"unknown SCBench task: {task}")
    turns = example["multi_turns"]
    context = context_text(task, example[example_context_field(task)])
    if task == "scbench_mf":
        context_prompt = _CONTEXT_TEMPLATES[task].format(
            prefix=turns[0]["input"], context=context
        )
    else:
        context_prompt = _CONTEXT_TEMPLATES[task].format(context=context)

    query_prompts = []
    for turn in turns:
        if task == "scbench_choice_eng":
            query = _QUERY_TEMPLATES[task].format(
                question=turn["input"],
                OPTION_A=turn["options"][0],
                OPTION_B=turn["options"][1],
                OPTION_C=turn["options"][2],
                OPTION_D=turn["options"][3],
            )
        elif task in ("scbench_qa_eng", "scbench_qa_chn"):
            query = _QUERY_TEMPLATES[task].format(question=turn["input"])
        elif task == "scbench_mf":
            target = re.findall(r"The .+ is", turn["input"])[0].lower()[:-3]
            query = _QUERY_TEMPLATES[task].format(
                prefix=f"What is {target}?", input=turn["input"]
            )
        else:
            query = turn["input"]
        if vt_terse_hint and task == "scbench_vt":
            query += VT_TERSE_HINT
        query_prompts.append(_chat_query(tok, query))

    labels = []
    for turn in turns:
        if task == "scbench_choice_eng":
            answer = turn["answer"]
            labels.append([answer, "ABCD"[turn["options"].index(answer)]])
        elif task == "scbench_qa_eng":
            labels.append([turn["answer"]])
        else:
            labels.append(turn["answer"])
    turn_tasks = (
        [turn["task"] for turn in turns]
        if task in _MIXED_TASKS
        else [None] * len(turns)
    )
    return [_chat_context(tok, context_prompt)] + query_prompts, labels, turn_tasks


def needle_index(task, rows):
    """Index every RepoQA ground-truth function in the full task parquet."""
    if task not in ("scbench_repoqa", "scbench_repoqa_and_kv"):
        return {}
    by_repo = defaultdict(list)
    for row in rows:
        for turn in row["multi_turns"]:
            if task == "scbench_repoqa_and_kv" and turn["task"] != "scbench_repoqa":
                continue
            by_repo[row["repo"]].append(
                {"name": turn["name"], "needle": turn["answer"]}
            )
    return dict(by_repo)
