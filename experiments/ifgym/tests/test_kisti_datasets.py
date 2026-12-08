"""CPU fixtures for the versioned prepared-dataset cache."""
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import kisti_datasets as datasets


def episode(sample_id: str, turns: int) -> dict:
    return {
        "sample_id": sample_id,
        "n_turns": turns,
        "turns": [{"rendered_prompt": f"prompt {sample_id} turn {index}"} for index in range(turns)],
    }


class PreparedDatasetCacheTests(unittest.TestCase):
    def setUp(self):
        self.cache_path_patch = patch.object(
            datasets, "_resolve_cache_root",
            side_effect=lambda plan, value, version_id: Path(value),
        )
        self.cache_path_patch.start()

    def tearDown(self):
        self.cache_path_patch.stop()

    def _fixture(self, root: Path) -> Path:
        counts = {"single": (3, 1, 1), "random": (2, 1, 1), "correlated": (2, 1, 1)}
        for phase, (train_count, val_count, test_count) in counts.items():
            phase_root = root / phase
            for split, count in (("train", train_count), ("val", val_count), ("test", test_count)):
                source = phase_root / split / "data.jsonl"
                source.parent.mkdir(parents=True, exist_ok=True)
                if split == "test":
                    # Test is deliberately not valid JSON. It must remain raw and unread.
                    source.write_text("test split remains untouched\n", encoding="utf-8")
                else:
                    source.write_text("".join(json.dumps(episode(f"{phase}-{split}-{i}", (i % 3) + 1)) + "\n"
                                              for i in range(count)), encoding="utf-8")
            summary = {}
            n_samples = {}
            for split, count in (("train", train_count), ("val", val_count), ("test", test_count)):
                n_samples[split] = count
                turns = [((index % 3) + 1) for index in range(count)]
                summary[split] = {
                    "n_samples_written": count,
                    "n_samples_failed": 0,
                    "n_turns_by_split": {phase: turns},
                }
            (phase_root / "split_manifest.json").write_text(
                json.dumps({"n_samples_per_split": n_samples, "summary_per_split": summary}),
                encoding="utf-8",
            )
        return root

    def _plan(self, root: Path, *, final_only: bool = True) -> dict:
        phases = [
            {"name": "single", "rows": 3, "trained_rows": 2, "dropped_rows": 1,
             "validation_rows": 1, "test_rows": 1, "train": "old", "validation": "old"},
            {"name": "multi", "rows": 4, "trained_rows": 4, "dropped_rows": 0,
             "validation_rows": 2, "test_rows": 2, "train": "old", "validation": "old"},
        ]
        return {
            "site": "hangang",
            "nodes": 1,
            "gpus_per_node": 4,
            "dataset_root": str(root),
            "runtime_bindings": {"scratch": "/scratch/test-user", "ifgym_root": str(datasets.REPO_ROOT)},
            "batch_size": 2,
            "phases": phases,
            "final_checkpoint_only": final_only,
            "execution_phase": {"train": "old", "validation": "old"} if final_only else None,
        }

    def _configure(self, plan: dict, cache_root: Path) -> None:
        with patch.object(datasets, "_cache_base", return_value=cache_root):
            datasets.configure_dataset_cache(plan)

    def test_manifest_inventory_uses_counts_and_stats_without_reading_raw_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._fixture(Path(tmp) / "source")
            counts = datasets.source_inventory(root)
            self.assertEqual(counts["single"]["train"]["rows"], 3)
            self.assertEqual(counts["random"]["val"]["max_turns"], 1)
            self.assertIn("bytes", counts["correlated"]["test"])

    def test_ordered_periodic_cache_keeps_one_stream_and_resume_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = self._fixture(base / "source")
            old = self._plan(source, final_only=False)
            self._configure(old, base / "cache")
            plan = self._plan(source, final_only=False)
            plan["ordered_curriculum"] = True
            plan["execution_phase"] = {"train": "old", "validation": "old"}
            self._configure(plan, base / "cache")
            self.assertNotEqual(old["dataset_cache"]["version_id"], plan["dataset_cache"]["version_id"])
            with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}):
                datasets.ensure_prepared_dataset_cache(plan)
            artifacts = plan["dataset_cache"]["artifacts"]
            expected = (Path(artifacts["single_train"]).read_text().splitlines()[:2]
                        + Path(artifacts["multi_train"]).read_text().splitlines()[:4])
            self.assertEqual(Path(plan["execution_phase"]["train"]).read_text().splitlines(), expected)
            saved_version = plan["dataset_cache"]["version_id"]
            saved_path = plan["execution_phase"]["train"]
            resumed = copy.deepcopy(plan)
            self._configure(resumed, base / "different-cache-override")
            self.assertEqual(resumed["dataset_cache"]["version_id"], saved_version)
            self.assertEqual(resumed["execution_phase"]["train"], saved_path)

    def test_cold_build_publishes_six_needed_files_and_warm_reuses_them(self):
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp)
            source = self._fixture(temp_root / "rl-fixture")
            plan = self._plan(source)
            self._configure(plan, temp_root / "cache")
            self.assertEqual(set(plan["dataset_cache"]["artifacts"]), {
                "single_train", "single_validation", "multi_train", "multi_validation",
                "curriculum_train", "curriculum_validation",
            })
            with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}, clear=False):
                wrapped = datasets.ensure_prepared_dataset_cache(plan)
                manifest = json.loads((Path(plan["dataset_cache"]["root"]) / datasets.MANIFEST_NAME).read_text())
                self.assertEqual(manifest["row_counts"]["curriculum_train"], 6)
                self.assertEqual(set(manifest["source_content_sha256"]), {
                    f"{phase}/{split}/data.jsonl" for phase in datasets.PHASES for split in ("train", "val")
                })
                self.assertEqual(set(manifest["artifact_content_sha256"]), set(plan["dataset_cache"]["artifacts"]))
                self.assertEqual(len(wrapped), 6)
                version = plan["dataset_cache"]["version_id"]
                (source / "single/test/data.jsonl").write_text("changed test content\n", encoding="utf-8")
                test_manifest = source / "single/split_manifest.json"
                value = json.loads(test_manifest.read_text())
                value["n_samples_per_split"]["test"] = 2
                value["summary_per_split"]["test"]["n_samples_written"] = 2
                value["summary_per_split"]["test"]["n_turns_by_split"]["single"].append(1)
                test_manifest.write_text(json.dumps(value), encoding="utf-8")
                warm_plan = self._plan(source)
                self._configure(warm_plan, temp_root / "cache")
                self.assertEqual(warm_plan["dataset_cache"]["version_id"], version)
                with patch.object(datasets, "_cold_build", side_effect=AssertionError("warm cache rebuilt")):
                    warm = datasets.ensure_prepared_dataset_cache(warm_plan)
                self.assertEqual(warm, wrapped)
                self.assertTrue((source / "single/test/data.jsonl").read_text().startswith("changed test"))

    def test_resume_keeps_saved_cache_paths_when_override_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = self._fixture(base / "source")
            original = self._plan(source, final_only=False)
            self._configure(original, base / "original-cache")
            saved = copy.deepcopy(original["dataset_cache"])
            resumed = self._plan(source, final_only=False)
            resumed["dataset_cache"] = saved
            self._configure(resumed, base / "changed-override")
            self.assertEqual(resumed["dataset_cache"]["root"], saved["root"])
            self.assertEqual(resumed["phases"][0]["train"], saved["artifacts"]["single_train"])
            self.assertEqual(resumed["phases"][1]["validation"], saved["artifacts"]["multi_validation"])

    def test_unrecognized_existing_cache_is_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = self._fixture(base / "source")
            plan = self._plan(source, final_only=False)
            self._configure(plan, base / "cache")
            root = Path(plan["dataset_cache"]["root"])
            root.mkdir(parents=True)
            sentinel = root / "user-data"
            sentinel.write_text("keep", encoding="utf-8")
            with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}, clear=False):
                with self.assertRaisesRegex(RuntimeError, "unreadable"):
                    datasets.ensure_prepared_dataset_cache(plan)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_failed_cold_validation_preserves_owned_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = self._fixture(base / "source")
            (source / "single/train/data.jsonl").write_text("not-json\n", encoding="utf-8")
            plan = self._plan(source, final_only=False)
            self._configure(plan, base / "cache")
            with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}, clear=False):
                with self.assertRaisesRegex(ValueError, "invalid JSON"):
                    datasets.ensure_prepared_dataset_cache(plan)
            parent = Path(plan["dataset_cache"]["root"]).parent
            partials = list(parent.glob(f".{plan['dataset_cache']['version_id']}.partial.*"))
            self.assertEqual(len(partials), 1)
            self.assertTrue(any(partials[0].iterdir()))

    def test_builder_guard_requires_allocated_job_marker(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "inside a HANGANG GPU job"):
                datasets.ensure_prepared_dataset_cache({})


if __name__ == "__main__":
    unittest.main()
