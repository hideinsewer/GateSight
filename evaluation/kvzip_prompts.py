PROMPT_FIRST = "\n\nRepeat the previous context exactly."
PROMPT_LATER = "\n\nRepeat the part of the previous context exactly, starting with"
PREV_POSTFIX = 8
N_SINK = 4
KVZIP_CHUNK = 2000   # from ruler_eval.py


def chat_split_texts(tokenizer):
    if not tokenizer.chat_template:
        raise RuntimeError("STOP: tokenizer has no chat template")
    dummy = "__CONTEXT_RECONSTRUCTION_SPLIT_7B91E6__"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": dummy}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if rendered.count(dummy) != 1:
        raise RuntimeError(
            f"STOP: dummy context occurred {rendered.count(dummy)} times in rendered chat"
        )
    prefix_text, suffix_text = rendered.split(dummy)
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
    return prefix_text, suffix_text, prefix_ids, suffix_ids


def reconstruction_pairs_ids(tokenizer, ctx_ids, suffix_ids, chunk_size):
    chunks = [ctx_ids[start : start + chunk_size] for start in range(0, len(ctx_ids), chunk_size)]
    pairs = []
    for i, a_ids in enumerate(chunks):
        prompt = PROMPT_FIRST if i == 0 else PROMPT_LATER
        q_ids = tokenizer.encode(prompt, add_special_tokens=False)
        if i:
            q_ids = q_ids + chunks[i - 1][-PREV_POSTFIX:]
        pairs.append((a_ids, q_ids, q_ids + suffix_ids + a_ids))
    return pairs
