"""RepoQA scoring used by SCBench.

Ported from microsoft/MInference ``scbench/repo_qa_utils.py`` at commit
``a4eb395f949ea39e871f9bc586d683390692c6be``. Portions copyright
Microsoft 2024, licensed under the MIT License.
"""

import re


FUNCTION_QUERY = {
    "python": "(function_definition name: (_)) @fdef",
    "java": "(method_declaration name: (_)) @fdef",
    "typescript": "(function_declaration name: (_)) @fdef",
    "rust": "(function_item name: (_)) @fdef",
    "cpp": "(function_definition declarator: (function_declarator declarator: (identifier))) @fdef",
    "go": "(function_declaration name: (_)) @fdef",
}


def compute_function_similarity(candidate_function, reference_function):
    """Return the official whitespace-token sentence BLEU similarity."""
    from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu

    candidate_tokens = re.split(r"\s+", candidate_function.strip())
    reference_tokens = re.split(r"\s+", reference_function.strip())
    return sentence_bleu(
        [reference_tokens],
        candidate_tokens,
        smoothing_function=SmoothingFunction().method4,
    )


def sanitize_output(model_output, lang):
    """Extract the first parsed function from the first fenced code blocks."""
    from tree_sitter_languages import get_language, get_parser

    model_output = model_output.strip()
    pattern = r"^```(?:\w+)?\s*\n(.*?)(?=^```)```"
    code_blocks = re.findall(pattern, model_output, re.DOTALL | re.MULTILINE)
    if not code_blocks:
        return model_output

    parser = get_parser(lang)
    function_query = get_language(lang).query(FUNCTION_QUERY[lang])
    for block in code_blocks:
        try:
            block_bytes = block.encode("utf-8")
            tree = parser.parse(block_bytes)
            for node, _ in function_query.captures(tree.root_node):
                return block_bytes[node.start_byte : node.end_byte].decode("utf-8")
        except Exception:  # Match the reference fallback to the first code block.
            pass
    return code_blocks[0]


def best_match(model_output, target_name, lang, needles):
    """Return whether the target is the highest-similarity repository function."""
    candidate = sanitize_output(model_output, lang)
    best_target = None
    best_similarity = 0.0
    for needle in needles:
        similarity = compute_function_similarity(candidate, needle["needle"])
        if similarity > best_similarity:
            best_similarity = similarity
            best_target = needle["name"]
    return best_target == target_name, best_target, best_similarity


def score_repoqa(model_output, target_name, lang, needles):
    """Return official pass@1 at threshold 0.8 with comments retained."""
    is_best, _, similarity = best_match(model_output, target_name, lang, needles)
    return float(is_best and similarity >= 0.8)
