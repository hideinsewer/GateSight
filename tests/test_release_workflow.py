import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evaluation.paths import artifact_state, recorded, save_json
from scripts.summarize_main_results import load_results, make_csv, result_groups

ROOT = Path(__file__).resolve().parents[1]
EVALUATORS = {
    "scbench_eval.py": "27b",
    "ruler_eval_vllm.py": "27b",
    "scbench_eval_qwen38next_session.py": "flashnext",
    "ruler_eval_qwen38next_session.py": "flashnext",
}


def resume_stage(filename):
    """Execute the real config/resume statements without importing GPU dependencies."""
    source = ROOT / "evaluation" / filename
    tree = ast.parse(source.read_text())
    main = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "main")
    assignments = {
        target.id: i for i, node in enumerate(main.body) if isinstance(node, ast.Assign)
        for target in node.targets if isinstance(target, ast.Name)
    }
    end = assignments["completed"] + 1 if "completed" in assignments else assignments["llm"]
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name in ("key", "plugin_digest", "resume_config_mismatch")]
    return compile(ast.Module(body=helpers + main.body[assignments["config"]:end], type_ignores=[]), str(source), "exec")


class ResumeTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.env = {}
        for variable in ("KVC_SCORER_PATH", "KVC_GATE_PATH", "KVC_TRI_STATS"):
            path = self.root / variable
            path.write_bytes(b"original")
            self.env[variable] = str(path)
        patcher = patch.dict(os.environ, self.env)
        patcher.start()
        self.addCleanup(patcher.stop)
        plugin = self.root / "plugin"
        plugin.mkdir()
        self.plugin = plugin / "__init__.py"
        self.plugin.write_text("")

    def initialize(self, filename):
        out = self.root / (filename + ".json")
        args = SimpleNamespace(
            task="scbench_kv", n_contexts=1, budgets=[0.1], methods=["ours"], arms=["ours"],
            max_input=4096, tasks=["cwe"], per_task=1, limit=None, parquet=self.root / "data.parquet",
            out=out, resume=True, seed_from=None, context_indices=None, ours_budget="flat",
        )
        namespace = dict(
            args=args, out=out, MODEL=str(self.root / "custom-checkpoint"), TENSOR_PARALLEL=1,
            tensor_parallel=1, MAX_MODEL_LEN=16384, MAX_CTX=4096, KVZIP_CHUNK=2048,
            PARQUET_SHA256="fixture-data-hash", artifact_state=artifact_state, recorded=recorded,
            json=json, os=os, Path=Path, hashlib=hashlib, plugin_path=str(self.plugin),
            scorer_path=self.env["KVC_SCORER_PATH"], tri_stats=self.env["KVC_TRI_STATS"],
            gate_path=self.env["KVC_GATE_PATH"], gate_weights=None,
        )
        stage = resume_stage(filename)
        exec(stage, namespace)
        payload = namespace["payload"]
        if "rows" in payload:
            method_field = "arm" if EVALUATORS[filename] == "flashnext" else "method"
            payload["rows"] = [{"context_index": 0, "query_index": 0, method_field: "ours", "budget": 0.1, "score": 0.25}]
        else:
            payload["items"] = {"cwe#0": {"task": "cwe", "runs": {"ours": {"0.1": {"score": 0.25}}}}}
        save_json(out, payload)
        return stage, namespace, out

    def test_unchanged_artifacts_resume_with_explicit_model_family(self):
        for filename, family in EVALUATORS.items():
            with self.subTest(evaluator=filename):
                stage, namespace, out = self.initialize(filename)
                before = out.read_bytes()
                exec(stage, namespace)
                self.assertEqual(namespace["config"]["model_family"], family)
                self.assertEqual(set(namespace["config"]["artifacts"]), {"scorer", "gate", "tri_stats"})
                self.assertEqual(out.read_bytes(), before)
                self.assertEqual(namespace["payload"], json.loads(before))

    def test_replaced_artifact_contents_reject_resume_without_overwriting(self):
        for filename in EVALUATORS:
            stage, namespace, out = self.initialize(filename)
            before = out.read_bytes()
            for variable, filename_on_disk in self.env.items():
                with self.subTest(evaluator=filename, artifact=variable):
                    path = Path(filename_on_disk)
                    path.write_bytes(b"modified")
                    try:
                        with self.assertRaisesRegex(ValueError, "resume configuration differs"):
                            exec(stage, namespace)
                        self.assertEqual(out.read_bytes(), before)
                    finally:
                        path.write_bytes(b"original")

    def test_changed_artifact_paths_reject_resume_even_with_identical_bytes(self):
        replacement = self.root / "replacement"
        replacement.write_bytes(b"original")
        for filename in EVALUATORS:
            stage, namespace, out = self.initialize(filename)
            before = out.read_bytes()
            for variable in self.env:
                with self.subTest(evaluator=filename, artifact=variable), patch.dict(os.environ, {variable: str(replacement)}):
                    with self.assertRaisesRegex(ValueError, "resume configuration differs"):
                        exec(stage, namespace)
                    self.assertEqual(out.read_bytes(), before)

    def test_legacy_results_cannot_silently_resume(self):
        for filename in EVALUATORS:
            with self.subTest(evaluator=filename):
                stage, namespace, out = self.initialize(filename)
                payload = json.loads(out.read_text())
                del payload["config"]["artifacts"]
                del payload["config"]["model_family"]
                save_json(out, payload)
                before = out.read_bytes()
                with self.assertRaisesRegex(ValueError, "new --out"):
                    exec(stage, namespace)
                self.assertEqual(out.read_bytes(), before)

    def test_27b_ruler_rejects_changed_tensor_parallelism(self):
        stage, namespace, _ = self.initialize("ruler_eval_vllm.py")
        namespace["tensor_parallel"] = 2
        with self.assertRaisesRegex(ValueError, "resume configuration differs"):
            exec(stage, namespace)


class ArtifactTests(unittest.TestCase):
    def test_relative_path_hash_and_absent_optional_artifact(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as directory:
            path = Path(directory) / "weights"
            path.write_bytes(b"abc")
            self.assertEqual(artifact_state(scorer=path, optional=None), {
                "scorer": {"path": str(path.relative_to(ROOT)),
                           "sha256": "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
                "optional": None,
            })

    def test_missing_artifact_fails(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                artifact_state(scorer=Path(directory) / "missing")


class SummaryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def result(self, config, name="ruler.json", rows=None):
        payload = {"config": config}
        if rows is None:
            payload["items"] = {"cwe#0": {"task": "cwe", "runs": {
                "no_prune": {"score": 1.0}, "ours": {"0.1": {"score": 0.5}},
            }}}
        else:
            payload["rows"] = rows
        path = self.root / name
        save_json(path, payload)
        return path

    def test_explicit_family_overrides_checkpoint_directory(self):
        for family in ("27b", "flashnext"):
            for directory in ("/weights/current", "/weights/Qwen3.8-27B", "/weights/Qwen3.8-Flash-Next-FP8"):
                with self.subTest(family=family, directory=directory):
                    path = self.result({"model_family": family, "model": directory})
                    results = load_results([path])
                    self.assertEqual(list(results), [(family, "ruler_4096")])
                    self.assertIn(f"ruler_4096_{family},ours,0.1,50.000000", make_csv(result_groups(results)))

    def test_custom_paths_do_not_collide_between_models(self):
        files = [self.result({"model_family": family, "model": "/weights/current"}, name=family + ".json")
                 for family in ("27b", "flashnext")]
        self.assertEqual(set(load_results(files)), {("27b", "ruler_4096"), ("flashnext", "ruler_4096")})

    def test_identifiable_legacy_results_remain_readable(self):
        cases = [
            ({"model": "/weights/Qwen3.8-27B"}, None, "27b", "ruler_4096"),
            ({"model": "/weights/current", "task": "ruler"}, None, "flashnext", "ruler_4096"),
            ({"model": "/weights/Qwen3.8-Flash-Next-FP8"}, None, "flashnext", "ruler_4096"),
            ({"model": "/weights/current", "task": "scbench_kv"}, [{"method": "ours"}], "27b", "scbench_kv"),
            ({"model": "/weights/current", "task": "scbench_kv"}, [{"arm": "ours"}], "flashnext", "scbench_kv"),
        ]
        for config, rows, family, task in cases:
            with self.subTest(config=config, rows=rows):
                self.assertEqual(list(load_results([self.result(config, rows=rows)])), [(family, task)])

    def test_unidentified_or_unknown_family_is_not_guessed(self):
        for config in ({"model": "/weights/current"}, {"model_family": "unknown", "model": "/weights/Qwen3.8-27B"}):
            with self.subTest(config=config):
                with self.assertRaisesRegex(SystemExit, "model_family"):
                    load_results([self.result(config)])


class WindowSweepTests(unittest.TestCase):
    def test_all_children_are_waited_and_any_failure_is_reported(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "bin"
            binary.mkdir()
            python = binary / "python"
            python.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$WINDOW" >> "$TEST_COMPLETED_WINDOWS"\n'
                              'case " $TEST_FAIL_WINDOWS " in *" $WINDOW "*) exit 7 ;; esac\nexit 0\n')
            python.chmod(0o700)
            output = root / "training"
            (output / "recordings").mkdir(parents=True)
            completed = root / "completed"
            for failures in ("", "3", "9", "12", "3 9", "3 9 12"):
                with self.subTest(failures=failures):
                    completed.write_text("")
                    env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ["PATH"],
                               TEST_FAIL_WINDOWS=failures, TEST_COMPLETED_WINDOWS=str(completed), TRAIN_DEVICE="cpu")
                    result = subprocess.run(["bash", str(ROOT / "training/qwen38_27b/run_window_sweep.sh"),
                                             str(output), "3 9 12"], env=env, capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 7 if failures else 0, result.stderr)
                    self.assertEqual(sorted(completed.read_text().splitlines()), ["12", "3", "9"])


if __name__ == "__main__":
    unittest.main()
