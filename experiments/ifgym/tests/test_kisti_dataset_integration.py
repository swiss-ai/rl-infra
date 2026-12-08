"""CPU-only integration checks for the KISTI shared dataset cache hooks."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import training
import workflow


class KistiDatasetIntegrationTests(unittest.TestCase):
    def test_cache_planning_uses_manifest_inventory_without_raw_inventory(self):
        expected = {phase: {split: {"rows": 1, "max_turns": 1, "bytes": 20, "mtime_ns": 30}
                            for split in ("train", "val", "test")}
                    for phase in workflow.SOURCE_PHASES}
        source_inventory = Mock(return_value=expected)
        with patch.dict(sys.modules, {"kisti_datasets": SimpleNamespace(source_inventory=source_inventory)}), \
                patch.object(workflow, "inventory", side_effect=AssertionError("raw JSONL inventory used")):
            result = workflow.planning_inventory(Path("/raw/dataset"), shared_dataset_cache=True)
        self.assertEqual(result, expected)
        source_inventory.assert_called_once_with(Path("/raw/dataset"))

    def test_new_plan_gets_versioned_cache_spec_and_resume_paths_are_saved(self):
        phase = {"name": "single", "train": "/run/single/train", "validation": "/run/single/val"}
        plan = {"shared_dataset_cache": True, "phases": [phase],
                "execution_phase": {"name": "curriculum", "train": "/run/curriculum/train",
                                    "validation": "/run/curriculum/val"}}
        spec = {"version_id": "v123", "root": "/scratch/prepared/v123", "fingerprint": {},
                "artifacts": {"single_train": "/scratch/prepared/v123/single/train.jsonl",
                              "single_validation": "/scratch/prepared/v123/single/validation.jsonl",
                              "curriculum_train": "/scratch/prepared/v123/curriculum/train.jsonl",
                              "curriculum_validation": "/scratch/prepared/v123/curriculum/validation.jsonl"}}
        def configure(current):
            current["phases"][0]["train"] = spec["artifacts"]["single_train"]
            current["phases"][0]["validation"] = spec["artifacts"]["single_validation"]
            current["execution_phase"]["train"] = spec["artifacts"]["curriculum_train"]
            current["execution_phase"]["validation"] = spec["artifacts"]["curriculum_validation"]
            return spec
        configure = Mock(side_effect=configure)
        with patch.dict(sys.modules, {"kisti_datasets": SimpleNamespace(configure_dataset_cache=configure)}):
            self.assertEqual(workflow.configure_shared_dataset_cache(plan), spec)
        self.assertEqual(plan["dataset_cache"], spec)
        self.assertEqual(phase["train"], spec["artifacts"]["single_train"])

        resumed = {"phases": [{"name": "single", "train": "/new/single/train",
                               "validation": "/new/single/val"}],
                   "execution_phase": {"name": "curriculum", "train": "/new/curriculum/train",
                                       "validation": "/new/curriculum/val"}}
        workflow.restore_dataset_cache_paths(resumed, spec)
        self.assertEqual(resumed["phases"][0]["train"], spec["artifacts"]["single_train"])
        self.assertEqual(resumed["execution_phase"]["validation"],
                         spec["artifacts"]["curriculum_validation"])

    def test_in_allocation_cache_build_updates_plan_before_wrapped_file_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "plan.json"
            plan = {"site": "hangang", "model": "apertus8b", "nodes": 1, "gpus_per_node": 4,
                    "shared_dataset_cache": True,
                    "runtime_bindings": {}, "dataset_cache": {"version_id": "v123"}}
            stats = {"/scratch/cache/single/train.jsonl": {"bytes": 100, "mtime_ns": 200}}
            ensure = Mock(return_value=stats)
            with patch.dict(sys.modules, {"kisti_datasets": SimpleNamespace(
                    ensure_prepared_dataset_cache=ensure)}), \
                    patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}):
                training.prepare_shared_dataset_cache(plan, manifest, "1285000")
            ensure.assert_called_once_with(plan)
            self.assertEqual(plan["wrapped_inventory"], stats)
            self.assertEqual(json.loads(manifest.read_text())["wrapped_inventory"], stats)

    def test_cache_builder_rejects_non_kisti_or_cpu_plan(self):
        plan = {"site": "hangang", "model": "apertus8b", "nodes": 1, "gpus_per_node": 0,
                "shared_dataset_cache": True}
        with patch.dict(os.environ, {"IFGYM_KISTI_GPU_JOB": "1"}):
            with self.assertRaisesRegex(RuntimeError, "validated KISTI GPU job"):
                training.prepare_shared_dataset_cache(plan, Path("/unused/plan.json"), "1285003")

    def test_legacy_cache_off_plan_does_not_call_cache_builder(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = {"run_id": "frozen", "wrapped_inventory": {"old": {"bytes": 1, "mtime_ns": 2}}}
            with patch.dict(sys.modules, {"kisti_datasets": SimpleNamespace(
                    ensure_prepared_dataset_cache=Mock(side_effect=AssertionError("cache builder called")))}):
                training.prepare_shared_dataset_cache(plan, Path(directory) / "plan.json", "1285001")
            self.assertFalse((Path(directory) / "plan.json").exists())
            self.assertEqual(plan["wrapped_inventory"], {"old": {"bytes": 1, "mtime_ns": 2}})

    def test_allocated_single_node_apertus_nccl_env_is_applied_and_recorded(self):
        with patch.dict(sys.modules, {"kisti_nccl": SimpleNamespace(
                configure_single_node_nccl=Mock(return_value={"NCCL_NET": "Socket",
                                                              "NCCL_NET_PLUGIN": "none"}))}), \
                patch.dict(os.environ, {}, clear=True):
            plan = {"site": "hangang", "model": "apertus8b", "nodes": 1, "gpus_per_node": 4,
                    "shared_dataset_cache": True, "runtime_bindings": {}}
            env = training.configure_allocated_kisti_runtime(plan, "1285002", record=True)
            self.assertEqual(os.environ["NCCL_NET"], "Socket")
            self.assertEqual(os.environ["NCCL_NET_PLUGIN"], "none")
            self.assertEqual(os.environ["IFGYM_KISTI_GPU_JOB"], "1")
        self.assertEqual(env, {"NCCL_NET": "Socket", "NCCL_NET_PLUGIN": "none"})
        self.assertEqual(plan["runtime_bindings"]["nccl_env"], env)

    def test_cold_cache_launch_defers_missing_artifact_check_to_allocated_job(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            artifacts = {"single_train": "/scratch/tester/ifgym/train-val-datasets/debug/v123/single/train.jsonl",
                         "single_validation": "/scratch/tester/ifgym/train-val-datasets/debug/v123/single/validation.jsonl"}
            phase = {"name": "single", "train": artifacts["single_train"],
                     "validation": artifacts["single_validation"],
                     "checkpoint_dir": str(run_dir / "checkpoints/single"),
                     "minimum_steps": 1, "target_step": 1}
            plan = {"run_id": "cold", "run_dir": str(run_dir), "site": "hangang", "model": "apertus8b",
                    "model_path": "/scratch/tester/models/apertus", "recipe": "/repo/recipe.yaml",
                    "partition": "intTest", "account": "in0138", "job_time": "01:00:00",
                    "checkpoint_deadline": "00:40:00", "nodes": 1, "gpus_per_node": 4,
                    "wandb_project": "test", "wandb_entity": "test", "max_total_sequence_length": 32768,
                    "shared_dataset_cache": True,
                    "dataset_cache": {"version_id": "v123", "root": "/scratch/tester/ifgym/train-val-datasets/debug/v123",
                                      "artifacts": artifacts},
                    "phases": [phase], "execution_phase": None,
                    "runtime_bindings": {"ifgym_root": "/repo", "prepared_checkout": "/scratch/tester/nemo-rl",
                                         "projects_dir": "/scratch/tester/projects", "nemo_rl_dir": "/scratch/tester/nemo-rl",
                                         "edf_name": "nemo-rl-ifgym-apertus8b-rollouts", "scratch": "/scratch/tester",
                                         "uv_link_mode": "hardlink", "wandb_key_file": "/users/tester/.wandb_api_key"}}

            def submit(command, *, env, stdout, stderr, check):
                Path(env["JOB_ID_FILE"]).write_text("123456\n")

            with patch("training.select_phase", return_value=(phase, None)), \
                    patch("training.latest_checkpoint", return_value=None), \
                    patch("training.phase_runtime_context", return_value={
                        "max_num_steps": 1, "max_num_epochs": 1, "scheduler_horizon": 1}), \
                    patch("training.phase_overrides", return_value=[]), \
                    patch("workflow.subprocess.run", side_effect=submit) as submit_call:
                workflow.launch(plan)

            env = submit_call.call_args.kwargs["env"]
            self.assertEqual(env["IFGYM_DEFER_DATASET_CACHE_VALIDATION"], "1")
            self.assertEqual(env["IFGYM_PLAN_FILE"], str(run_dir / "plan.json"))
            self.assertEqual(env["IFGYM_PLAN_PYTHON"], sys.executable)
            self.assertEqual(env["IFGYM_TRAIN_FILE"], artifacts["single_train"])
            self.assertEqual(env["IFGYM_CHECKPOINT_DIR"], phase["checkpoint_dir"])
            self.assertEqual(json.loads((run_dir / "plan.json").read_text())["shared_dataset_cache"], True)

    def test_kisti_launchers_default_shared_cache_flag(self):
        for name in ("apertus8b-debug-kisti.sh", "apertus8b-debug-3k-kisti.sh",
                     "chonk-9n-normal-kisti.sh", "chonk-12n-normal-kisti.sh"):
            text = (workflow.HERE / name).read_text()
            self.assertIn("IFGYM_KISTI_SHARED_DATASET_CACHE:-1", text, name)
            self.assertIn("--shared-dataset-cache", text, name)

    def test_hangang_continuation_records_checkpoint_without_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            phase = {"name": "single", "checkpoint_dir": str(run_dir / "checkpoints/single"),
                     "train": "/data/train.jsonl", "validation": "/data/validation.jsonl"}
            plan = {"run_id": "continuation", "run_dir": str(run_dir), "site": "hangang",
                    "nodes": 1, "checkpoint_deadline": "00:40:00", "partition": "debug",
                    "account": "account", "job_time": "01:00:00", "wandb_project": "test",
                    "wandb_entity": "test", "max_total_sequence_length": 32768,
                    "model": "apertus8b", "model_path": "/model"}
            bindings = {"gym_venv_dir": "/venv", "wandb_key_file": "/key",
                        "ifgym_root": "/repo", "prepared_checkout": "/checkout",
                        "projects_dir": "/projects", "nemo_rl_dir": "/nemo-rl",
                        "edf_name": "edf", "uv_link_mode": "hardlink", "site": "hangang"}
            result = SimpleNamespace(stdout="Submitted batch job 456\n", stderr="")
            with patch("training.select_phase", return_value=(phase, None)), \
                    patch("training.latest_checkpoint", return_value=None), \
                    patch("training.continuation_runtime_bindings", return_value=bindings), \
                    patch("training.phase_runtime_context", return_value={
                        "max_num_steps": 1, "max_num_epochs": 1, "scheduler_horizon": 1}), \
                    patch("training.phase_overrides", return_value=[]), \
                    patch("training.subprocess.run", return_value=result) as submit_call:
                training.submit_next(plan, "/config.yaml", 1, "single", "123")
            submit_call.assert_not_called()
            receipt = json.loads((run_dir / "submissions/after-123.json").read_text())
            self.assertEqual(receipt["status"], "manual_resume_required")
            self.assertEqual(receipt["resume_settings"]["WORKFLOW_OPTIONS"], ["--resume"])
            self.assertNotIn("job_id", receipt)
            with patch("training.subprocess.run") as repeated_submit:
                training.submit_next(plan, "/config.yaml", 1, "single", "123")
            repeated_submit.assert_not_called()


if __name__ == "__main__":
    unittest.main()
