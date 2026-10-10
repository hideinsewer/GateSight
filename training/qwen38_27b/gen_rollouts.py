#!/usr/bin/env python3
"""Stage A of the self-rollout label: sample M future probes per document with vLLM.

For every document C the prompt is  prefix_ids + ctx_ids (+ suffix_ids in the `assistant` format),
i.e. exactly the token stream the HF recorder / evaluator prefill, and the model samples M rollouts
Z^(m) ~ P_theta(. | prompt) with its own generation defaults (temperature 1.0, top_p 0.95, top_k 20).
The rollouts are only offline future probes: they are written as token ids (+ text) to a JSONL file
that the HF recorder (record_roll_qwen38.py) replays teacher-forced to compute the LOO influence U.

usage: python training/qwen38_27b/gen_rollouts.py --out results/qwen38_27b_training/rollouts.jsonl
"""
import argparse
import json
import os
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def chat_split(tokenizer):
    """Chat text before / after the user content, as in record_roll_qwen38.py."""
    dummy = "__CONTEXT_RECONSTRUCTION_SPLIT_7B91E6__"
    rendered = tokenizer.apply_chat_template(
        [{"role": "user", "content": dummy}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if rendered.count(dummy) != 1:
        raise RuntimeError(f"STOP: dummy context occurred {rendered.count(dummy)} times in rendered chat")
    prefix_text, suffix_text = rendered.split(dummy)
    prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix_text, add_special_tokens=False)
    return prefix_text, suffix_text, prefix_ids, suffix_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("KVC_MODEL", str(REPO / "models/Qwen3.8-27B")))
    ap.add_argument("--docs", default=str(REPO / "data/corpus/nemotron_docs.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-ctx", type=int, default=2048)
    ap.add_argument("--m", type=int, default=4, help="rollouts per document")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--min-tokens", type=int, default=8)
    ap.add_argument("--format", choices=["assistant", "continue"], default="assistant",
                    help="assistant: prefix+ctx+suffix, the model answers as the assistant (deployment format); "
                         "continue: prefix+ctx, the model continues inside the user turn")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mem", type=float, default=0.85)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--eager", action="store_true")
    ap.add_argument("--max-num-seqs", type=int, default=256,
                    help="hybrid model: each decoding sequence needs one Mamba cache block (525 available at 0.85)")
    a = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tok = AutoTokenizer.from_pretrained(a.model)
    prefix_text, suffix_text, prefix_ids, suffix_ids = chat_split(tok)
    print(f"prefix_ids={prefix_ids} suffix_ids={suffix_ids} format={a.format}", flush=True)

    docs = json.load(open(a.docs, encoding="utf-8"))
    if a.limit:
        docs = docs[: a.limit]
    prompts, records = [], []
    for index, doc in enumerate(docs):
        ctx_ids = tok(doc["ctx"], add_special_tokens=False).input_ids[-a.max_ctx:]
        prompt_ids = prefix_ids + ctx_ids + (suffix_ids if a.format == "assistant" else [])
        if len(prompt_ids) + a.max_tokens > a.max_model_len:
            raise SystemExit(f"STOP: doc {index} prompt {len(prompt_ids)} + {a.max_tokens} > max_model_len")
        prompts.append({"prompt_token_ids": prompt_ids})
        records.append(dict(index=index, doc_id=str(doc["id"]), subset=str(doc["subset"]),
                            n_full=len(ctx_ids), prompt_tokens=len(prompt_ids)))
    print(f"{len(prompts)} prompts; n_full min/max = {min(r['n_full'] for r in records)}/"
          f"{max(r['n_full'] for r in records)}", flush=True)

    t0 = time.perf_counter()
    llm = LLM(model=a.model, dtype="bfloat16", max_model_len=a.max_model_len, gpu_memory_utilization=a.mem,
              enforce_eager=a.eager, enable_prefix_caching=False, limit_mm_per_prompt={"image": 0, "video": 0},
              tensor_parallel_size=1, seed=a.seed, max_num_seqs=a.max_num_seqs)
    print(f"LOAD_SECONDS {time.perf_counter() - t0:.1f}", flush=True)
    sp = SamplingParams(n=a.m, temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                        max_tokens=a.max_tokens, min_tokens=a.min_tokens, seed=a.seed, skip_special_tokens=True)
    t1 = time.perf_counter()
    outs = llm.generate(prompts, sp)
    gen_seconds = time.perf_counter() - t1

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    total_tokens, stopped, lengths = 0, 0, []
    with open(a.out, "w", encoding="utf-8") as handle:
        for pos, (rec, out) in enumerate(zip(records, outs)):
            if list(out.prompt_token_ids) != prompts[pos]["prompt_token_ids"]:
                raise SystemExit(f"STOP: prompt token ids changed inside vLLM for doc {rec['index']}")
            rollouts = []
            for o in out.outputs:
                ids = list(o.token_ids)
                if len(ids) < 1:
                    raise SystemExit(f"STOP: empty rollout for doc {rec['index']}")
                rollouts.append({"ids": ids, "text": o.text, "finish": o.finish_reason})
                total_tokens += len(ids)
                lengths.append(len(ids))
                stopped += o.finish_reason == "stop"
            rec = dict(rec, format=a.format, sampling=dict(temperature=a.temperature, top_p=a.top_p, top_k=a.top_k,
                                                          max_tokens=a.max_tokens, min_tokens=a.min_tokens, seed=a.seed),
                       rollouts=rollouts)
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    lengths.sort()
    print(f"GEN_SECONDS {gen_seconds:.1f} docs={len(records)} rollouts={len(lengths)} tokens={total_tokens} "
          f"len min/median/max={lengths[0]}/{lengths[len(lengths)//2]}/{lengths[-1]} "
          f"stopped_by_eos={stopped}/{len(lengths)} -> {a.out}", flush=True)
    print("ROLLOUTS_DONE", flush=True)


if __name__ == "__main__":
    main()
