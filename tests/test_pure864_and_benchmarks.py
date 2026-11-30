import csv
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for extra_dir in (
    ROOT,
    ROOT / "evaluation",
    ROOT / "plugin" / "qwen38_27b",
    ROOT / "plugin" / "qwen38_flash_next",
    ROOT / "training" / "qwen38_flash_next",
):
    if str(extra_dir) not in sys.path:
        sys.path.insert(0, str(extra_dir))

import aime_decoding_eval as aime_eval
import extra_benchmarks as extra
import scbench_metrics
from evaluation.paths import artifact_state, recorded, save_json
from gate_table import FULL_LAYERS as FN_GATE_LAYERS, aggregate_gate_table
from kvc_plugin import scorer as scorer_27b
from qwen38next_kvc import scorer as scorer_fn
from scripts import summarize_main_results as summary
from tests.test_release_workflow import EVALUATORS, resume_stage


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=list(map(ord, text)))

    def apply_chat_template(self, messages, **kwargs):
        return "<chat>" + messages[-1]["content"] + "<assistant>"


class Pure864ArtifactAndScorerTests(unittest.TestCase):
    def test_27b_shipped_scorer_is_pure864_and_position_free(self):
        path = ROOT / "configs/qwen38_27b/mlp_scorers_umax.npz"
        with np.load(path) as npz:
            meta = json.loads(str(npz["meta_json"]))
            self.assertFalse(meta.get("uses_age_feats", True))
            self.assertEqual(int(meta["window"]), 6)
            self.assertEqual(npz["free3__full__L0__kv0__W1"].shape, (64, 432))
            for fi in range(1, 16):
                self.assertEqual(npz[f"free3__full__L{fi}__kv0__W1"].shape, (64, 864))

        self.assertFalse(hasattr(scorer_27b, "age_feats"))
        rng = torch.Generator().manual_seed(42)
        feats = torch.randn((48, 20, 48, 3), generator=rng, dtype=torch.float32) * 0.25
        batched = scorer_27b.scorer_scores(feats, 20, "cpu", str(path))
        serial = scorer_27b.scorer_scores_serial(feats, 20, "cpu", str(path))
        np.testing.assert_allclose(batched, serial, rtol=1e-5, atol=1e-6)

        # Position invariance: prepending arbitrary prefix tokens cannot alter scores of later tokens.
        prefix = torch.randn((48, 7, 48, 3), generator=rng, dtype=torch.float32)
        shifted = scorer_27b.scorer_scores(torch.cat([prefix, feats], dim=1), 27, "cpu", str(path))
        np.testing.assert_allclose(shifted[:, 7:, :], batched, rtol=1e-5, atol=1e-6)

    def test_flashnext_shipped_scorer_is_pure864_and_position_free(self):
        path = ROOT / "configs/qwen38_flash_next/block_scorer.npz"
        with np.load(path) as npz:
            meta = json.loads(str(npz["meta_json"]))
            self.assertFalse(meta.get("uses_age_feats", True))
            self.assertEqual(int(meta["window"]), 6)
            self.assertEqual(meta.get("selection_unit"), "qsa_block_mean")
            self.assertEqual(npz["sparse_loo_token__full__L0__kv0__W1"].shape, (64, 432))
            for fi in range(1, 12):
                self.assertEqual(npz[f"sparse_loo_token__full__L{fi}__kv0__W1"].shape, (64, 864))

        self.assertFalse(hasattr(scorer_fn, "age_feats"))
        rng = torch.Generator().manual_seed(99)
        feats = torch.randn((36, 16, 48, 3), generator=rng, dtype=torch.float32) * 0.25
        batched = scorer_fn.paper_transfer_scores(feats, 16, str(path))
        serial = scorer_fn.paper_transfer_scores_serial(feats, 16, str(path))
        np.testing.assert_allclose(batched, serial, rtol=1e-5, atol=1e-6)

        prefix = torch.randn((36, 8, 48, 3), generator=rng, dtype=torch.float32)
        shifted = scorer_fn.paper_transfer_scores(torch.cat([prefix, feats], dim=1), 24, str(path))
        np.testing.assert_allclose(shifted[:, 8:], batched, rtol=1e-5, atol=1e-6)

    def test_both_scorers_reject_legacy_age_feature_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad_27b = Path(tmp, "bad_27b.npz")
            np.savez(
                bad_27b,
                meta_json=np.asarray(json.dumps({
                    "arch": "mlp",
                    "linear_layers": scorer_27b.LINEAR_LAYERS,
                    "full_layers": scorer_27b.FULL_LAYERS,
                    "signals": ["beta", "g", "vnorm"],
                    "uses_age_feats": True,
                    "kind": "free3",
                    "window": 6,
                })),
            )
            with self.assertRaisesRegex(AssertionError, "age_feats"):
                scorer_27b._load_scorer(str(bad_27b), "cpu")

            bad_fn = Path(tmp, "bad_fn.npz")
            np.savez(
                bad_fn,
                meta_json=np.asarray(json.dumps({
                    "arch": "mlp",
                    "linear_layers": scorer_fn.LINEAR_LAYERS,
                    "full_layers": scorer_fn.FULL_LAYERS,
                    "signals": ["beta", "g", "vnorm"],
                    "uses_age_feats": True,
                    "kind": "sparse_loo_token",
                    "window": 6,
                })),
            )
            with self.assertRaisesRegex(AssertionError, "age_feats"):
                scorer_fn._load_scorer(str(bad_fn), "cpu")


class GateAllocationAndQSATests(unittest.TestCase):
    def test_27b_24head_layer_mean_and_kvzip_global_budgets(self):
        gate_path = ROOT / "configs/qwen38_27b/gate_heads.json"
        raw = np.asarray(json.loads(gate_path.read_text())["scores"]["mean"], dtype=np.float64)
        expected_kv = raw.reshape(16, 4, 6).mean(-1)
        np.testing.assert_allclose(scorer_27b.kv_gate_scores(str(gate_path)), expected_kv, rtol=1e-12)

        kept_gate, ev_gate = scorer_27b.budget_layers(128, 8, 0.25, "lpow1.0")
        kept_flat, _ = scorer_27b.budget_layers(128, 8, 0.25, "flat")
        self.assertEqual(sum(kept_gate), sum(kept_flat))
        self.assertTrue(all(k + e == 128 and 8 <= k <= 128 for k, e in zip(kept_gate, ev_gate)))

        rng = np.random.default_rng(7)
        scores = rng.standard_normal((16, 64, 4)).astype(np.float32) + np.arange(16)[:, None, None] * 0.4
        kept_glob, ev_glob = scorer_27b.kvzip_global_budget(scores, 64, 4, 0.25)
        self.assertEqual(sum(kept_glob), 16 * (4 + round(0.25 * 60)))
        self.assertGreater(kept_glob[-1], kept_glob[0])
        self.assertEqual([k + e for k, e in zip(kept_glob, ev_glob)], [64] * 16)

    def test_flashnext_24head_gate_table_and_native_qsa_block_pooling(self):
        gate_path = ROOT / "configs/qwen38_flash_next/gate_heads_qwen38next.npz"
        with np.load(gate_path) as z:
            expected_w = z["gate_heads"].astype(np.float64).mean(1)
        np.testing.assert_allclose(
            scorer_fn.gate_layer_weights(gate_path, model="Qwen/Qwen3.8-Flash-Next-FP8"),
            expected_w,
            rtol=1e-12,
        )
        kept, evicted = scorer_fn.budget_layers(128, 8, 0.25, "gate", str(gate_path))
        flat, _ = scorer_fn.budget_layers(128, 8, 0.25, "flat")
        self.assertEqual(sum(kept), sum(flat))
        self.assertTrue(all(k % 4 == 0 and e % 4 == 0 for k, e in zip(kept, evicted)))

        # Native 4-token QSA block-mean selection: block 2 ([8..11]) mean=5.0 beats block 1 ([4..7]) mean=3.0
        # even if block 1 has a single outlier token of 11.0.
        scores = np.zeros((12, 16), dtype=np.float32)
        scores[:, 4:8] = np.array([11.0, 1.0, 0.0, 0.0], dtype=np.float32)
        scores[:, 8:12] = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float32)
        tok_keep, blk_keep = scorer_fn.select_keep(scores, 16, 4, [8] * 12, "paper_transfer")
        for fi in range(12):
            self.assertEqual(blk_keep[fi].tolist(), [0, 2])
            self.assertEqual(tok_keep[fi].tolist(), [0, 1, 2, 3, 8, 9, 10, 11])

        for rel in (
            "plugin/qwen38_flash_next/qwen38next_kvc/sessions.py",
            "plugin/qwen38_flash_next/qwen38next_kvc/worker_patch.py",
        ):
            self.assertNotIn("regroup_qsa", (ROOT / rel).read_text())

        with tempfile.TemporaryDirectory() as tmp:
            rec_dir = Path(tmp, "records")
            rec_dir.mkdir()
            heads = np.linspace(0.05, 0.85, 12 * 24, dtype=np.float32).reshape(12, 24)
            np.savez(
                rec_dir / "doc_00000.npz",
                gate_heads=heads,
                n_ctx=np.asarray(16, dtype=np.int64),
                full_layers=np.asarray(FN_GATE_LAYERS, dtype=np.int32),
                meta_json=np.asarray(json.dumps({"model": "models/Qwen3.8-Flash-Next-FP8"})),
            )
            out_gate = Path(tmp, "gate.npz")
            rep = aggregate_gate_table(rec_dir, out_gate)
            np.testing.assert_allclose(rep["layer_weights"], heads.astype(np.float64).mean(1).tolist(), rtol=1e-12)

    def test_kvzap_scoring_and_trainer_self_checks(self):
        rng = np.random.default_rng(19)
        with tempfile.TemporaryDirectory() as tmp:
            p27 = Path(tmp, "kvzap_27b.npz")
            arrays_27 = {"meta_json": np.asarray(json.dumps({"arch": "kvzap_mlp", "full_layers": scorer_27b.FULL_LAYERS}))}
            for fi in range(16):
                arrays_27[f"L{fi}__W1"] = rng.standard_normal((8, 5120)).astype(np.float32) * 0.02
                arrays_27[f"L{fi}__b1"] = rng.standard_normal(8).astype(np.float32)
                arrays_27[f"L{fi}__W2"] = rng.standard_normal((4, 8)).astype(np.float32)
                arrays_27[f"L{fi}__b2"] = rng.standard_normal(4).astype(np.float32)
            np.savez(p27, **arrays_27)
            hidden_27 = torch.randn(13, 5120, dtype=torch.bfloat16)
            full_27 = scorer_27b.kvzap_chunk_scores(hidden_27, 3, path=str(p27))
            for tp in (1, 2, 4):
                h = 4 // tp
                parts = [scorer_27b.kvzap_chunk_scores(hidden_27, 3, path=str(p27), head_start=r * h, num_kv_heads=h) for r in range(tp)]
                torch.testing.assert_close(torch.cat(parts, dim=1), full_27, rtol=1e-6, atol=1e-6)

        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "TRAIN_DEVICE": "cpu"}
        for script in (
            ROOT / "training/qwen38_27b/scorer_train_mlp.py",
            ROOT / "training/qwen38_27b/train_kvzap.py",
            ROOT / "training/qwen38_flash_next/train_kvzap.py",
        ):
            res = subprocess.run([sys.executable, str(script), "--self-check"], env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(res.returncode, 0, res.stderr)


class BenchmarksDecodingAndSummaryTests(unittest.TestCase):
    def test_squad_and_gsm8k_kvzip_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            squad_path = Path(tmp, "squad.json")
            squad_path.write_text(json.dumps({
                "data": [{
                    "title": "Demo",
                    "paragraphs": [{
                        "context": "Gated DeltaNet layers maintain fixed-size recurrent matrix states.",
                        "qas": [
                            {"question": "What layers maintain recurrent states?", "answers": [{"text": "Gated DeltaNet"}]},
                            {"question": "Are the matrix states fixed-size?", "answers": [{"text": "fixed-size"}]},
                        ],
                    }],
                }]
            }), encoding="utf-8")
            examples, _ = extra.load_squad(squad_path, n=0)
            self.assertEqual(len(examples), 1)
            self.assertEqual(len(examples[0]["questions"]), 2)
            examples[0]["max_new_tokens"] = 64
            ctx_ids, q_data, prot = extra.prepare_extra_example(examples[0], "squad", FakeTokenizer(), max_input=4096, block_size=4)
            self.assertEqual(len(ctx_ids) % 4, 0)
            self.assertEqual(prot % 4, 0)
            self.assertEqual(len(q_data), 2)
            self.assertEqual(scbench_metrics.score_one("There are 3 heads.", ["three"], "squad"), 1.0)
            self.assertAlmostEqual(
                scbench_metrics.score_summary(
                    [{"score": 1.0, "prediction": "the gated deltanet", "ground_truth": ["Gated DeltaNet"]}], "squad"
                )["mean_squad_f1"],
                1.0,
            )

            gsm_path = Path(tmp, "gsm.jsonl")
            long_setup = " ".join(["Alice collects 12 shells every morning and 8 shells every afternoon"] * 8)
            gsm_path.write_text(
                json.dumps({"question": "Short. How much?", "answer": "#### 5"}) + "\n"
                + json.dumps({"question": f"{long_setup}. How many shells in total?", "answer": "steps\n#### 20"}) + "\n",
                encoding="utf-8",
            )
            gsm_ex, _ = extra.load_gsm8k_kvzip(gsm_path, n=0, min_context_tokens=72)
            self.assertEqual(len(gsm_ex), 1)
            self.assertEqual(gsm_ex[0]["query"], "How many shells in total?")
            self.assertEqual(scbench_metrics.score_one("12 + 8 = 20. The answer is 20.", "20", "gsm8k_kvzip"), 1.0)

    def test_aime_decoding_budget_math_and_online_scoring(self):
        self.assertEqual(
            scbench_metrics.score_one("<think>scratch \\boxed{999}</think>\nFinal answer: \\boxed{042}", "42", "aime24"),
            1.0,
        )
        self.assertEqual(
            scbench_metrics.score_one("<think>work</think>\\boxed{336}", "336^\\circ", "aime25"),
            1.0,
        )
        gate_w = np.linspace(0.02, 0.46, 16).tolist()
        cur_lens = [5000] * 16
        bounded = aime_eval.allocate_decoding_layer_budgets(4096, min_protected=132, gate_weights=gate_w, cur_lengths=cur_lens)
        self.assertEqual(sum(bounded), 16 * 4096)
        self.assertTrue(all(132 <= k <= 5000 for k in bounded))
        self.assertEqual(bounded[-1], 5000)

        rng = np.random.default_rng(11)
        mid_layers = [rng.standard_normal((5000 - 132, 4)).astype(np.float32) + fi * 0.2 for fi in range(16)]
        kvzap_b = aime_eval.allocate_decoding_global_score_budgets(mid_layers, cur_lens, 4096, min_protected=132)
        self.assertEqual(sum(kvzap_b), 16 * 4096)
        self.assertGreater(kvzap_b[-1], kvzap_b[0])

        scorer_path = ROOT / "configs/qwen38_27b/mlp_scorers_umax.npz"
        stacked = scorer_27b._stacked_params(str(scorer_path), "cpu", 0, 4)
        torch.manual_seed(77)
        feat_bank = torch.randn((48, 12, 48, 3), dtype=torch.float32) * 0.05
        all_pos = np.tile(np.arange(12, dtype=np.int64), (4, 1))
        sc_decode = aime_eval.score_retained_tokens(feat_bank, all_pos, fi=1, stacked_params=stacked, device="cpu")
        sc_prefill = scorer_27b.scorer_scores(feat_bank, 12, "cpu", str(scorer_path))[1]
        np.testing.assert_allclose(sc_decode, sc_prefill, rtol=1e-5, atol=1e-6)

    def test_kvzap_optional_artifact_in_evaluator_resume_and_summary_formatting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {}
            for var in ("KVC_SCORER_PATH", "KVC_GATE_PATH", "KVC_TRI_STATS", "KVC_KVZAP_PATH"):
                p = root / var
                p.write_bytes(b"weights")
                env[var] = str(p)
            plugin_dir = root / "plugin"
            plugin_dir.mkdir()
            plugin_init = plugin_dir / "__init__.py"
            plugin_init.write_text("")
            with patch.dict(os.environ, env):
                for filename in EVALUATORS:
                    out = root / (filename + ".json")
                    args = SimpleNamespace(
                        task="scbench_kv", n_contexts=1, budgets=[0.1],
                        methods=["ours", "kvzap"], arms=["ours", "kvzap"],
                        max_input=4096, tasks=["cwe"], per_task=1, limit=None,
                        parquet=root / "data.parquet", out=out, resume=True,
                        seed_from=None, context_indices=None, ours_budget="flat",
                    )
                    ns = dict(
                        args=args, out=out, MODEL=str(root / "ckpt"), TENSOR_PARALLEL=1,
                        tensor_parallel=1, MAX_MODEL_LEN=16384, MAX_CTX=4096, KVZIP_CHUNK=2048,
                        PARQUET_SHA256="fixture", artifact_state=artifact_state, recorded=recorded,
                        json=json, os=os, Path=Path, hashlib=__import__("hashlib"),
                        plugin_path=str(plugin_init), scorer_path=env["KVC_SCORER_PATH"],
                        tri_stats=env["KVC_TRI_STATS"], gate_path=env["KVC_GATE_PATH"], gate_weights=None,
                    )
                    stage = resume_stage(filename)
                    exec(stage, ns)
                    self.assertEqual(set(ns["config"]["artifacts"]), {"scorer", "gate", "tri_stats", "kvzap"})

            save_json(root / "squad.json", {
                "config": {"task": "squad", "model_family": "27b"},
                "rows": [
                    {"method": "ours_pyramid", "budget": 0.1, "score": 0.75},
                    {"method": "kvzap", "budget": 0.1, "score": 0.5},
                ],
            })
            save_json(root / "aime24.json", {
                "config": {"task": "aime24", "model_family": "27b"},
                "rows": [
                    {"method": "ours", "budget": 4096, "score": 0.9},
                    {"method": "streamingllm", "budget": 4096, "score": 0.5},
                ],
            })
            groups = summary.result_groups(summary.load_results([root / "squad.json", root / "aime24.json"]))
            rows = list(csv.DictReader(io.StringIO(summary.make_csv(groups))))
            self.assertIn({"benchmark": "squad_27b", "method": "ours-pyramid", "p": "0.1", "accuracy": "75.000000"}, rows)
            self.assertIn({"benchmark": "squad_27b", "method": "kvzap", "p": "0.1", "accuracy": "50.000000"}, rows)
            self.assertIn({"benchmark": "aime24_27b", "method": "ours", "p": "4096", "accuracy": "90.000000"}, rows)


if __name__ == "__main__":
    unittest.main()
