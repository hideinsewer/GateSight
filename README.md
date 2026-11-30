# GateSight

Code and trained estimators for **GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs**.

**Junjie Li, Jiong Lou, Jie Li** — Shanghai Jiao Tong University

GateSight is a query-agnostic KV-cache eviction method for hybrid models that interleave Gated-DeltaNet (GDN)
layers with full- or sparse-attention layers. A lightweight, position-free MLP estimator reads only the native
write and forget signals of the preceding six GDN layers (`β`, `g`, and `‖v‖` across 48 GDN value heads;
`432 → 64 → 1` on the first attention layer and `864 → 64 → 1` on deeper layers, GELU + sigmoid, zero positional
features) and scores attention KV entries without computing or materialising attention matrices. Per-layer budgets
are allocated via exact bounded water-filling proportional to each attention layer's mean output-gate magnitude
across all 24 query heads. On Qwen3.8-Flash-Next, token scores are pooled over native 4-token QSA blocks by block
mean, compacting both main K/V pages and `compressed_key_cache` block summaries directly. Inside vLLM, the plugin
physically reclaims evicted pages and reuses compacted sessions across queries (`fork_session`). In code and
result files the GateSight arm is labelled `ours`.

```bash
git clone https://github.com/hideinsewer/GateSight.git
cd GateSight
```

## Repository layout

```
configs/      shipped pure-GDN estimators, 24-head gate tables and TriAttention statistics
data/         RULER-4096 (shipped); SCBench, SQuAD, GSM8K, AIME24/25 and corpus fetched here
docker/       environment (Dockerfile, pinned requirements, vLLM patches) and experiment runners
evaluation/   SCBench, SQuAD, GSM8K, RULER-4096, AIME24/25 decoding evaluators, metrics & timing
models/       checksum manifests of the two base checkpoints (downloaded here)
plugin/       vLLM plugins: qwen38_27b (Qwen3.8-27B) and qwen38_flash_next (Qwen3.8-Flash-Next)
scripts/      model download, SCBench prefetch, result summary
tests/        CPU regression checks for pure-864 scorers, allocations, benchmarks and resume safety
training/     training corpus, rollout LOO utility labels, GateSight and KVzap trainers
```

All paths are relative to the repository root; outputs go to `results/`.

## Environment

Two Docker images, one per model (Python 3.12, torch 2.13.0+cu130):

```bash
bash docker/fetch_vendor.sh          # vLLM nightly and FlashInfer wheels for the Flash-Next image
bash docker/build.sh all             # images kvc-qwen38-27b and kvc-qwen38-flashnext
docker/run.sh 27b --gpu 0 -- <command>          # repository mounted at /workspace
docker/run.sh flashnext --gpu 0,1 -- <command>  # several GPUs = tensor parallelism
```

The Qwen3.8-27B image uses vLLM 0.28.0 (`docker/requirements-qwen38_27b.txt`). The Flash-Next image builds
vLLM from commit `c5d840ff6` with the PLE-offload patches in `docker/patches/`. The plugins require eager
execution, prefix caching off and one sequence at a time; the evaluators configure this. In the paper,
Qwen3.8-27B runs on one H200 per job, and Qwen3.8-Flash-Next on two H200s (tensor parallel 2) for SCBench
and one H200 for RULER-4096, SQuAD and GSM8K.

## Models and artifacts

The trained GateSight estimators and calibration artifacts are included in `configs/`.
Download the base model checkpoints inside the Docker environment built above:

```bash
docker/run.sh 27b --gpu 0 -- python scripts/download_models.py --model all
```

The downloader pins the revisions of `Qwen/Qwen3.8-27B` and `Qwen/Qwen3.8-Flash-Next-FP8` and verifies their SHA-256 checksums.

| file | content |
|---|---|
| `configs/qwen38_27b/mlp_scorers_umax.npz` | GateSight estimator for Qwen3.8-27B (64 per-head MLPs, `432→64→1` on L0, `864→64→1` on L1–L15) |
| `configs/qwen38_27b/gate_heads.json` | 24-query-head output-gate means of Qwen3.8-27B (water-filling layer budgets) |
| `configs/qwen38_flash_next/block_scorer.npz` | GateSight estimator for Qwen3.8-Flash-Next (24 MLPs, `432→64→1` on L0, `864→64→1` on L1–L11) |
| `configs/qwen38_flash_next/gate_heads_qwen38next.npz` | 24-query-head output-gate table of Qwen3.8-Flash-Next (water-filling layer budgets) |
| `configs/*/tri_stats*.npz` | TriAttention query statistics (baseline) |

## Data

- SCBench (`microsoft/SCBench`, pinned revision): downloaded and verified on first use;
  `python scripts/fetch_scbench.py` fetches all twelve tasks in advance.
- SQuAD v1.1 (`squad`, 100 shared passages / 800 multi-turn QAs), GSM8K (`gsm8k_kvzip` sentence-split setup prefix `≥72` tokens + `gsm8k`), and AIME 2024 / 2025 (`aime24`, `aime25`, 30 problems each): pinned URLs verified by SHA-256 in `evaluation/extra_benchmarks.py`.
- RULER-4096: `data/ruler_4096/test-00000-of-00001.parquet`, 13 tasks × 100 samples generated with NVIDIA RULER
  (commit `c3f5e3b4`, `max_seq_length 4096`, `random_seed 42`, `model_template_type base`, Qwen3.8-27B tokenizer).
- Training corpus: 2,428 documents from `nvidia/Nemotron-Pretraining-Dataset-sample` (pinned revision), and the
  TriAttention calibration text, both verified by SHA-256:

  ```bash
  uv run --no-project --with datasets==5.0.1 --with transformers==5.15.1 python training/build_corpus.py
  ```

## Main experiments

**Prefill eviction** (`ours`, SnapKV, TriAttention, KeyDiff, KVzip, and optional KVzap via `--kvzap` once trained;
kept fractions `0.9 … 0.1`) across the 12 SCBench tasks, 13 RULER-4096 tasks, SQuAD, and GSM8K. Each shared
context is prefilled once, scored, physically forked per method and budget, and reused across all queries:

```bash
docker/run.sh 27b --gpu 0 -- bash docker/run_main_experiments.sh 27b
docker/run.sh 27b --gpu 0 -- bash docker/run_main_experiments.sh 27b --tasks squad gsm8k_kvzip
docker/run.sh flashnext --gpu 0,1 -- bash docker/run_main_experiments.sh flashnext --tasks scbench_kv scbench_prefix_suffix scbench_vt scbench_repoqa scbench_qa_eng scbench_qa_chn scbench_choice_eng scbench_many_shot scbench_summary scbench_mf scbench_summary_with_needles scbench_repoqa_and_kv
docker/run.sh flashnext --gpu 0 -- bash docker/run_main_experiments.sh flashnext --tasks ruler_4096 squad
```

Per-query results are written to `results/qwen38_27b/<task>.json` and `results/qwen38_flash_next/<task>.json`
(resumable), with `summary.md` and `data_main_results.csv` per model. `--smoke` runs two contexts and two budgets; `--dry-run` prints the plan.

Resume checks verify the paths and SHA-256 hashes of the active artifacts (`scorer`, `gate`, `tri_stats`, and
`kvzap` when enabled). Changed artifacts, or older results without these checks, require a new `--result-name`
(runner) or `--out` (evaluator); existing results are left untouched.

**32K online reasoning decoding** (AIME 2024 and AIME 2025 on Qwen3.8-27B; `enable_thinking=True`, 32K max length,
compacting the 16 full-attention caches every 128 steps to `4096`, `3072`, or `2048` entries per head while
leaving all 48 GDN recurrent states untouched):

```bash
docker/run.sh 27b --gpu 0 -- python evaluation/aime_decoding_eval.py --task aime24 --resume
docker/run.sh 27b --gpu 0 -- python evaluation/aime_decoding_eval.py --task aime25 --resume
```

**Layer-allocation ablation** (Qwen3.8-27B; `ours` gate water-filling, `ours_flat`, `ours_pyramid`, and
`ours_adakv` with the same estimator on SCBench `kv`, `qa_eng`, `many_shot` and RULER-4096 `cwe`,
`niah_multiquery`, `niah_multivalue`, `niah_single_3`):

```bash
docker/run.sh 27b --gpu 0 -- bash docker/run_allocation_ablation.sh
```

**Scoring cost** (median of three runs after a warm-up, at 4K, 16K, 64K and 256K tokens; scoring alone, without
token selection):

```bash
docker/run.sh 27b --gpu 0 -- python evaluation/measure_scoring_cost_qwen38_27b.py
docker/run.sh flashnext --gpu 0,1 -- python evaluation/measure_scoring_cost_qwen38next.py
```

## Training the estimators

The GateSight label of an entry is its rollout utility: the model samples four continuations of each document
(≤128 tokens), and for every continuation token the exact leave-one-out change of the attention output when the
entry is deleted is recorded; the label is the maximum over the rollout tokens, normalised per document, layer
and KV head.

Qwen3.8-27B (rollouts with vLLM, recording with Hugging Face, 64 pure-GDN MLPs with BCE + GELU, 500 positions
per document, 12 epochs, leave-one-subset-out evaluation):

```bash
docker/run.sh 27b --gpu 0 -- bash training/qwen38_27b/run_training.sh
docker/run.sh 27b --gpu 0 -- bash training/qwen38_27b/run_window_sweep.sh    # 3/9/12 preceding GDN layers
docker/run.sh 27b --gpu 0 -- python plugin/qwen38_27b/tri_calibrate.py \
    --model models/Qwen3.8-27B --input data/corpus/tri_calib_text.txt --output results/tri_stats.npz
```

Qwen3.8-Flash-Next (rollouts, leave-one-out labels on the model's actual sparse-attention support, 24 pure-GDN
MLPs over 12 epochs, the 24-head output-gate table and, with `--tri-stats`, the TriAttention statistics):

```bash
docker/run.sh flashnext --gpu 0 -- bash docker/run_flashnext_scorer_training.sh --tri-stats
```

Optional KVzap hidden-state MLP baselines (trained on the same 2,428 Nemotron documents against `log(KVzip+)`):

```bash
docker/run.sh 27b --gpu 0 -- python training/qwen38_27b/train_kvzap.py
docker/run.sh flashnext --gpu 0 -- python training/qwen38_flash_next/train_kvzap.py
```

Point `KVC_SCORER_PATH`, `KVC_GATE_PATH`, `KVC_TRI_STATS` and `KVC_KVZAP_PATH` at custom outputs when evaluating retrained artifacts.

The CPU regression suite runs without a GPU:

```bash
python3 -m unittest discover -s tests -v
```

## Citation

```bibtex
@misc{li2026gatesight,
  title = {GateSight: Recurrent Memory Anticipates Attention Memory for Query-Agnostic KV Eviction in Hybrid LLMs},
  author = {Li, Junjie and Lou, Jiong and Li, Jie},
  year = {2026},
  url = {https://github.com/hideinsewer/GateSight}
}
```

## License

The original code and GateSight estimator artifacts are released under the [MIT License](LICENSE).
Portions of `evaluation/scbench_metrics.py`, `evaluation/scbench_repoqa.py` and `evaluation/scbench_tasks.py`
follow the SCBench reference implementation (MIT); their attribution notices are retained.
External base models and datasets retain their respective licenses.
