"""CPU-only curriculum planning and checkpoint handoff checks."""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import sys
import types
import unittest
from unittest.mock import patch

import workflow
from workflow import (PHASES, SOURCE_PHASES, atomic_json, default_output_root, make_plan,
                      require_inactive_jobs, require_scratch_run, staged_apertus_path,
                      validate_resume_order)
from training import (allocation_context, allocation_deadline, latest_checkpoint, phase_overrides,
                      continuation_runtime_bindings, phase_runtime_context, seed_phase, select_phase,
                      submit_archive, submit_next)


def fixture_plan(root, model="apertus8b", mode="full", dataset=None, validation_file=None):
    args = argparse.Namespace(model=model, mode=mode, dataset=dataset or mode, output_root=Path(root),
                              run_id="fixture", dataset_root=Path(root) / "raw", validation_file=validation_file, account="infra01",
                              partition="debug" if mode == "debug" else "preemptable",
                              site="alps", ordered_curriculum=False,
                              checkpoint_root=Path(root) / "fixture/checkpoints")
    counts = {phase: {split: {"rows": n} for split, n in zip(("train", "val", "test"),
              (160, 20, 20) if args.dataset == "debug" else (32000, 4000, 4000))} for phase in SOURCE_PHASES}
    limits = {"max_nodes": 4 if mode == "debug" else None,
              "job_seconds": 5400 if mode == "debug" else 86400, "source": "fixture"}
    plan = make_plan(args, counts, limits)
    plan["runtime_bindings"]["gym_venv_dir"] = str(Path(root) / "gym-venv")
    plan["runtime_bindings"]["wandb_key_file"] = "/users/tester/.wandb_api_key"
    return plan


class InterleavedStreamsTests(unittest.TestCase):
    def test_preserves_three_unequal_streams_and_every_row(self):
        from workflow import merge_interleaved_jsonl
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inputs = [root / str(index) for index in range(3)]
            for path, lines in zip(inputs, ["a1\na2\n", "b1\n", "c1\nc2\nc3"]):
                path.write_text(lines)
            output = root / "interleaved.jsonl"
            self.assertEqual(merge_interleaved_jsonl(inputs, output), 6)
            self.assertEqual(output.read_text().splitlines(), ["a1", "b1", "c1", "a2", "c2", "c3"])
            with self.assertRaisesRegex(ValueError, "at least one"):
                merge_interleaved_jsonl([], output)
            self.assertEqual(output.read_text().splitlines(), ["a1", "b1", "c1", "a2", "c2", "c3"])


class CheckpointStorageTests(unittest.TestCase):
    def plan(self, root, *, site="alps", explicit=None, saved=None):
        args = argparse.Namespace(
            model="apertus8b", mode="full", dataset="full", output_root=Path(root) / "runs",
            run_id="fixture", dataset_root=Path(root) / "raw", validation_file=None,
            account="infra01", partition="preemptable", site=site, ordered_curriculum=True,
            checkpoint_root=explicit,
        )
        counts = {phase: {split: {"rows": rows} for split, rows in
                         zip(("train", "val", "test"), (160, 20, 20))} for phase in SOURCE_PHASES}
        limits = {"max_nodes": None, "job_seconds": 86400, "source": "fixture"}
        return make_plan(args, counts, limits, saved_plan=saved)

    def test_new_clariden_plan_keeps_all_checkpoint_paths_on_capstor_scratch(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"USER": "tester", "NEMO_RL_CHECKPOINT_ROOT": ""}), \
                patch("workflow.Path.glob", return_value=[]):
            plan = self.plan(directory)
        root = Path("/capstor/scratch/cscs/tester/ifgym/checkpoints/fixture")
        self.assertEqual(plan["checkpoint_root"], str(root))
        self.assertEqual([phase["checkpoint_dir"] for phase in plan["phases"]],
                         [str(root / "single"), str(root / "multi")])
        self.assertEqual(plan["phases"][1]["initial_resume_source"], str(root / "single/step_<final>"))
        self.assertEqual(plan["execution_phase"]["checkpoint_dir"], str(root / "curriculum"))
        self.assertTrue(plan["run_dir"].startswith(directory))

    def test_clariden_base_override_and_explicit_per_run_directory(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"NEMO_RL_CHECKPOINT_ROOT": str(Path(directory) / "base")}):
            plan = self.plan(directory)
            explicit = Path(directory) / "chosen-run-directory"
            explicit_plan = self.plan(directory, explicit=explicit)
        self.assertEqual(plan["checkpoint_root"], str(Path(directory) / "base/fixture"))
        self.assertEqual(explicit_plan["checkpoint_root"], str(explicit))
        self.assertEqual(explicit_plan["execution_phase"]["checkpoint_dir"], str(explicit / "curriculum"))

    def test_hangang_keeps_checkpoints_under_run_outputs(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"NEMO_RL_CHECKPOINT_ROOT": "/ignored/new-clariden-base"}):
            plan = self.plan(directory, site="hangang")
        root = Path(plan["run_dir"]) / "checkpoints"
        self.assertEqual(plan["checkpoint_root"], str(root))
        self.assertEqual(plan["execution_phase"]["checkpoint_dir"], str(root / "curriculum"))

    def test_legacy_saved_plan_retains_historical_root_and_saved_phase_directories(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.dict(os.environ, {"NEMO_RL_CHECKPOINT_ROOT": str(Path(directory) / "new-base")}):
            run_dir = Path(directory) / "runs/fixture"
            saved = {"run_dir": str(run_dir), "phases": []}
            plan = self.plan(directory, explicit=Path(directory) / "ignored", saved=saved)
            self.assertEqual(plan["checkpoint_root"], str(run_dir / "checkpoints"))
            self.assertEqual(plan["phases"][0]["checkpoint_dir"], str(run_dir / "checkpoints/single"))
            saved["phases"] = [{"name": "single", "checkpoint_dir": str(Path(directory) / "old-single")}]
            saved["execution_phase"] = {"checkpoint_dir": str(Path(directory) / "old-execution")}
            plan = self.plan(directory, saved=saved)
            self.assertEqual(plan["phases"][0]["checkpoint_dir"], saved["phases"][0]["checkpoint_dir"])
            self.assertEqual(plan["phases"][1]["initial_resume_source"],
                             str(Path(saved["phases"][0]["checkpoint_dir"]) / "step_<final>"))
            self.assertEqual(plan["execution_phase"]["checkpoint_dir"],
                             saved["execution_phase"]["checkpoint_dir"])

    def test_saved_root_and_existing_checkpoint_win_over_new_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = self.plan(directory, explicit=Path(directory) / "original")
            checkpoint = Path(saved["phases"][0]["checkpoint_dir"]) / "step_7"
            checkpoint.mkdir(parents=True)
            with patch.dict(os.environ, {"NEMO_RL_CHECKPOINT_ROOT": str(Path(directory) / "new-base")}):
                plan = self.plan(directory, explicit=Path(directory) / "ignored", saved=saved)
            self.assertEqual(plan["checkpoint_root"], saved["checkpoint_root"])
            self.assertEqual(plan["phases"][0]["current_checkpoint"], str(checkpoint))
            self.assertEqual(plan["execution_phase"], saved["execution_phase"])
            self.assertEqual([phase["minimum_steps"] for phase in plan["phases"]],
                             [phase["minimum_steps"] for phase in saved["phases"]])

    def test_resume_cli_preserves_saved_checkpoint_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            saved = self.plan(directory, explicit=Path(directory) / "original")
            atomic_json(Path(saved["run_dir"]) / "plan.json", saved)
            argv = ["workflow.py", "--model", "apertus8b", "--mode", "full", "--run-id", "fixture",
                    "--output-root", str(Path(directory) / "runs"), "--dataset-root", str(Path(directory) / "raw"),
                    "--site", "alps", "--resume", "--dry-run", "--cached-limits"]
            output = io.StringIO()
            with patch.object(sys, "argv", argv), \
                    patch.dict(os.environ, {"NEMO_RL_CHECKPOINT_ROOT": str(Path(directory) / "new-base")}), \
                    patch("workflow.query_limits", return_value=saved["limits"]), \
                    patch("workflow.planning_inventory", return_value=saved["inventory"]), redirect_stdout(output):
                workflow.main()
            plan = json.loads(output.getvalue())
            self.assertEqual(plan["checkpoint_root"], saved["checkpoint_root"])
            self.assertEqual(plan["execution_phase"]["checkpoint_dir"], saved["execution_phase"]["checkpoint_dir"])


class WorkflowTests(unittest.TestCase):
    def test_v3_plan_uses_full_context_and_eleven_node_recipe(self):
        plan = fixture_plan("/tmp/v3-plan", model="chonk-v3")
        self.assertEqual(plan["nodes"], 11)
        self.assertEqual(plan["max_total_sequence_length"], 131072)
        self.assertEqual(plan["max_new_tokens"], 8192)
        self.assertEqual(plan["packing_budgets"], {"train_mb_tokens": 131072, "logprob_mb_tokens": 131072})
        self.assertIn("chonk-lc-131k-v0.3-iter_0017903", plan["model_path"])

    def test_task_variants_resolve_context_and_generation_limits(self):
        checkout = os.environ.get("IFGYM_NEMO_RL_DIR")
        if not checkout:
            self.skipTest("set IFGYM_NEMO_RL_DIR to an available prepared checkout")
        expert = Path(workflow.HERE).parents[1]
        for task, context, new_tokens in (
            ("chonk-v3-11n", 131072, 8192), ("chonk-v3-14n", 131072, 8192),
            ("chonk-v3-12h", 131072, 8192), ("apertus8b-debug", 32768, 2048),
        ):
            with self.subTest(task=task):
                config = workflow.effective_config(expert / "dev" / f"{task}.yaml", Path(checkout))
                policy = config["policy"]
                self.assertEqual(policy["max_total_sequence_length"], context)
                self.assertEqual(policy["generation"]["max_new_tokens"], new_tokens)
                # The alias is resolved by OmegaConf at launch against the value checked above.
                self.assertEqual(policy["generation"]["vllm_cfg"]["max_model_len"],
                                 "${policy.max_total_sequence_length}")

    def test_v3_recipe_uses_one_optimizer_batch_for_each_rollout(self):
        import yaml
        recipe = Path(workflow.HERE).parents[1] / "dev/recipes/chonk-v3.yaml"
        config = yaml.safe_load(recipe.read_text())
        self.assertEqual(config["grpo"]["num_prompts_per_step"], 128)
        self.assertEqual(config["grpo"]["num_generations_per_prompt"], 16)
        self.assertEqual(config["policy"]["train_global_batch_size"], 2048)
        self.assertEqual(config["policy"]["train_micro_batch_size"], 1)
        self.assertEqual(config["grpo"]["num_prompts_per_step"] * config["grpo"]["num_generations_per_prompt"],
                         config["policy"]["train_global_batch_size"])

    def test_v3_node_variants_preserve_generation_layout_in_phase(self):
        for model, nodes, generation in (("chonk-v3", 11, 3), ("chonk-v3-14n", 14, 6)):
            with self.subTest(model=model):
                plan = fixture_plan("/tmp/layout", model=model)
                self.assertEqual((plan["nodes"], plan["generation_nodes"]), (nodes, generation))
                overrides = phase_overrides(plan, plan["phases"][0], 0, "fixture")
                self.assertIn(f"policy.generation.colocated.resources.num_nodes={generation}", overrides)

    def test_new_runs_default_to_scratch_and_honor_overrides(self):
        with patch.dict(os.environ, {"USER": "tester"}, clear=True):
            self.assertEqual(default_output_root(), Path("/iopsstor/scratch/cscs/tester/ifgym/runs"))
            self.assertEqual(staged_apertus_path(),
                             Path("/iopsstor/scratch/cscs/tester/models/Apertus-8B-Instruct-2509"))
        with patch.dict(os.environ, {"USER": "tester", "IFGYM_OUTPUT_ROOT": "/tmp/custom-runs",
                                     "IFGYM_APERTUS_MODEL_DIR": "/tmp/apertus"}, clear=True):
            self.assertEqual(default_output_root(), Path("/tmp/custom-runs"))
            self.assertEqual(staged_apertus_path(), Path("/tmp/apertus"))
        with self.assertRaisesRegex(ValueError, "read-only Store"):
            require_scratch_run(Path("/capstor/store/cscs/tester/runs/x"))

    def test_hangang_explicit_model_root_and_finite_time(self):
        checkout = os.environ.get("IFGYM_NEMO_RL_DIR")
        if not checkout:
            self.skipTest("set IFGYM_NEMO_RL_DIR to an available prepared checkout")
        with tempfile.TemporaryDirectory() as directory, \
                patch("workflow.Path.home", return_value=Path(directory)), \
                patch.dict(os.environ, {"USER": "tester", "SITE": "hangang",
                                       "IFGYM_NEMO_RL_DIR": checkout,
                                       "IFGYM_CHONK_MODEL_DIR": "/scratch/tester/models/chonk-v3"}, clear=True):
            self.assertEqual(default_output_root(), Path("/scratch/tester/ifgym/runs"))
            self.assertEqual(staged_apertus_path(), Path("/scratch/tester/models/Apertus-8B-Instruct-2509"))
            args = argparse.Namespace(model="chonk-v3", mode="full", dataset="full",
                                      output_root=Path(directory) / "runs", run_id="hangang",
                                      dataset_root=Path(directory) / "datasets", account="in0138",
                                      partition="intTest", site="hangang", requested_job_seconds=12 * 3600)
            counts = {phase: {split: {"rows": 32000 if split == "train" else 4000}
                              for split in ("train", "val", "test")} for phase in SOURCE_PHASES}
            plan = make_plan(args, counts, {"max_nodes": None, "job_seconds": None, "source": "live"})
            self.assertEqual(plan["job_seconds"], 12 * 3600)
            self.assertEqual(plan["model_path"], "/scratch/tester/models/chonk-v3")
            self.assertNotIn("capstor", plan["model_path"])
            self.assertEqual(plan["archive_root"], "/appsdata/tester/ifgym/runs")
            self.assertEqual(plan["site"], "hangang")
            self.assertEqual(plan["runtime_bindings"]["site"], "hangang")
            self.assertEqual(plan["runtime_bindings"]["chonk_model_dir"], plan["model_path"])
            self.assertTrue(plan["transfer_script"].endswith("transfer-kisti.sh"))

    def test_hangang_caps_requested_time_and_honors_chonk_override(self):
        checkout = os.environ.get("IFGYM_NEMO_RL_DIR")
        if not checkout:
            self.skipTest("set IFGYM_NEMO_RL_DIR to an available prepared checkout")
        with tempfile.TemporaryDirectory() as directory, \
                patch("workflow.Path.home", return_value=Path(directory)), \
                patch.dict(os.environ, {"USER": "tester", "SITE": "hangang",
                                       "IFGYM_CHONK_MODEL_DIR": "/scratch/tester/models/custom",
                                       "IFGYM_NEMO_RL_DIR": checkout}, clear=True):
            args = argparse.Namespace(model="chonk-v3", mode="debug", dataset="debug",
                                      output_root=Path(directory) / "runs", run_id="hangang-debug",
                                      dataset_root=Path(directory) / "datasets", account="in0138",
                                      partition="intTest", site="hangang", requested_job_seconds=90 * 60)
            counts = {phase: {split: {"rows": 32000 if split == "train" else 4000}
                              for split in ("train", "val", "test")} for phase in SOURCE_PHASES}
            plan = make_plan(args, counts, {"max_nodes": None, "job_seconds": 60 * 60, "source": "live"})
            self.assertEqual(plan["job_seconds"], 60 * 60)
            self.assertEqual(plan["model_path"], "/scratch/tester/models/custom")
            self.assertEqual(plan["runtime_bindings"]["chonk_model_dir"], plan["model_path"])

    def test_validation_file_override_is_hashed_and_used_without_changing_default(self):
        import hashlib
        with tempfile.TemporaryDirectory() as directory:
            validation_file = Path(directory) / "validation.jsonl"
            validation_file.write_text('{"sample_id":"only"}\n')
            plan = fixture_plan(directory, validation_file=validation_file)
            self.assertEqual(plan["validation_file"], str(validation_file.resolve()))
            self.assertEqual(plan["validation_file_sha256"], hashlib.sha256(
                validation_file.read_bytes()).hexdigest())
            phase = plan["phases"][0]
            overrides = phase_overrides(plan, phase, 0, "fixture")
            self.assertIn(f"data.validation.data_path={validation_file.resolve()}", overrides)

        default_plan = fixture_plan("/tmp/default-validation")
        default_phase = default_plan["phases"][0]
        default_overrides = phase_overrides(default_plan, default_phase, 0, "fixture")
        self.assertIn(f"data.validation.data_path={default_phase['validation']}", default_overrides)

    def test_yaml_training_values_are_planned_and_not_reinjected(self):
        apertus = fixture_plan("/tmp/a", mode="debug")
        chonk = fixture_plan("/tmp/c", model="chonk-v3", mode="full")
        apertus_values = phase_overrides(apertus, apertus["phases"][0], 0, "a")
        chonk_values = phase_overrides(chonk, chonk["phases"][0], 0, "c")
        self.assertEqual((apertus["batch_size"], apertus["validation_period"]), (32, 5))
        self.assertEqual((chonk["batch_size"], chonk["validation_period"]), (128, 10))
        static_prefixes = (
            "grpo.num_prompts_per_step=", "grpo.val_period=", "grpo.max_num_steps=",
            "grpo.max_num_epochs=", "checkpointing.enabled=", "checkpointing.save_optimizer=",
            "checkpointing.metric_name=", "checkpointing.keep_top_k=", "data.shuffle=",
            "data.num_workers=", "data.max_input_seq_length=", "data.train.dataset_name=",
            "logger.wandb_enabled=", "policy.sequence_packing.enabled=",
        )
        for overrides in (apertus_values, chonk_values):
            self.assertFalse(any(value.startswith(static_prefixes) for value in overrides))

    def test_plan_uses_changed_resolved_yaml_prompt_and_validation_values(self):
        import yaml

        args = argparse.Namespace(model="apertus8b", mode="debug", dataset="debug",
                                  output_root=Path("/tmp"), run_id="yaml-values",
                                  dataset_root=Path("/tmp/raw"), account="infra01", partition="debug")
        counts = {phase: {split: {"rows": n} for split, n in zip(("train", "val", "test"), (160, 20, 20))}
                  for phase in SOURCE_PHASES}
        recipe = {
            "cluster": {"num_nodes": 2, "gpus_per_node": 4},
            "grpo": {"num_prompts_per_step": 16, "num_generations_per_prompt": 16,
                     "val_period": 7, "async_grpo": {"enabled": True}},
            "checkpointing": {"enabled": True, "save_optimizer": True, "save_period": 11,
                              "keep_top_k": 1},
            "policy": {"max_total_sequence_length": 32768, "train_global_batch_size": 256,
                       "generation": {"max_new_tokens": 77, "colocated": {"resources": {"num_nodes": 1}}}, "sequence_packing": {"enabled": False}},
            "data": {"shuffle": False, "num_workers": 0, "max_input_seq_length": None,
                     "train": {"dataset_name": "NemoGymDataset"},
                     "validation": {"dataset_name": "NemoGymDataset"}},
            "logger": {"wandb_enabled": True,
                       "wandb": {"log_nemo_gym_full_result_tables": True}},
            "env": {"should_log_nemo_gym_responses": False},
        }
        with tempfile.TemporaryDirectory() as root:
            config_dir = Path(root)
            recipe_name = "custom-apertus.yaml"
            (config_dir / recipe_name).write_text(yaml.safe_dump({"recipe": "training.yaml"}))
            (config_dir / "training.yaml").write_text(yaml.safe_dump(recipe))
            (config_dir / "experts").mkdir()
            (config_dir / "experts/main.yaml").write_text("{}\n")
            args.output_root = config_dir / "runs"
            with patch("workflow.HERE", config_dir), patch("workflow.INFRA", config_dir), \
                    patch("workflow.MODELS", {"apertus8b": recipe_name}):
                plan = make_plan(args, counts, {"max_nodes": 4, "job_seconds": 5400, "source": "fixture"})
        self.assertEqual((plan["batch_size"], plan["validation_period"]), (16, 7))
        self.assertTrue(plan["async_mode"])
        self.assertEqual(plan["nodes"], 2)
        self.assertEqual((plan["checkpoint_save_period"], plan["max_new_tokens"]), (11, 77))
        self.assertEqual(plan["phases"][0]["minimum_steps"], 10)

    def test_archive_submit_records_dependency_and_does_not_duplicate(self):
        with tempfile.TemporaryDirectory() as root:
            plan = {"run_dir": root, "run_id": "archive-test", "archive_root": "/store/runs"}
            result = argparse.Namespace(stdout="Submitted batch job 456\n", stderr="")
            with patch("training.subprocess.run", return_value=result) as submit:
                submit_archive(plan, "123")
                submit_archive(plan, "123")
            self.assertEqual(submit.call_count, 1)
            self.assertEqual(submit.call_args.args[0][1:3], ["stage-out", root])
            self.assertEqual(submit.call_args.args[0][-2:], ["--dependency", "afterok:123"])
            receipt = json.loads((Path(root) / "submissions/archive.json").read_text())
            self.assertEqual((receipt["status"], receipt["job_id"]), ("submitted", "456"))

    def test_archive_submit_failure_does_not_raise_or_mark_training_failed(self):
        with tempfile.TemporaryDirectory() as root:
            plan = {"run_dir": root, "run_id": "archive-test", "archive_root": "/store/runs"}
            failure = subprocess.CalledProcessError(1, "transfer", stderr="xfer unavailable")
            with patch("training.subprocess.run", side_effect=failure):
                submit_archive(plan, "123")
            receipt = json.loads((Path(root) / "submissions/archive.json").read_text())
            self.assertEqual(receipt["status"], "submission_failed")
            self.assertIn("xfer unavailable", receipt["error"])

    def test_resume_ignores_completed_job_ids_but_rejects_active_run(self):
        with patch("workflow.subprocess.run", return_value=argparse.Namespace(stdout="999\n")) as query:
            require_inactive_jobs(["123"])
            self.assertIn("-u", query.call_args.args[0])
            self.assertNotIn("-j", query.call_args.args[0])
        with patch("workflow.subprocess.run", return_value=argparse.Namespace(stdout="123\n")):
            with self.assertRaisesRegex(ValueError, "active"):
                require_inactive_jobs(["123"])

    def test_all_model_mode_and_dataset_plans(self):
        with tempfile.TemporaryDirectory() as root:
            for model in ("apertus8b", "chonk-v3"):
                for mode in ("debug", "full"):
                    for dataset in ("debug", "full"):
                        plan = fixture_plan(root, model, mode, dataset)
                        self.assertEqual([p["name"] for p in plan["phases"]], list(PHASES))
                        batch = 32 if model == "apertus8b" else 128
                        rows = 160 if dataset == "debug" else 32000
                        self.assertEqual(plan["batch_size"], batch)
                        self.assertEqual(plan["phases"][0]["rows"], rows)
                        self.assertEqual(plan["phases"][1]["rows"], rows * 2)
                        self.assertEqual(plan["phases"][0]["trained_rows"], rows // batch * batch)
                        self.assertEqual(plan["phases"][1]["trained_rows"], rows * 2 // batch * batch)
                        self.assertEqual(plan["phases"][0]["dropped_rows"], rows % batch)
                        self.assertEqual(plan["phases"][1]["dropped_rows"], (rows * 2) % batch)
                        self.assertEqual(plan["phases"][1]["validation_rows"], (20 if dataset == "debug" else 4000) * 2)
                        self.assertEqual(plan["phases"][1]["test_rows"], (20 if dataset == "debug" else 4000) * 2)
                        single_steps = rows // batch
                        multi_steps = rows * 2 // batch
                        self.assertEqual(plan["phases"][0]["minimum_steps"], single_steps)
                        self.assertEqual(plan["phases"][1]["minimum_steps"], multi_steps)
                        self.assertEqual(plan["phases"][1]["start_step"], single_steps)
                        self.assertEqual(plan["phases"][1]["target_step"], single_steps + multi_steps)
                        self.assertTrue(plan["drop_last"])
                        self.assertEqual(
                            any("nodes;" in blocker for blocker in plan["blockers"]),
                            mode == "debug" and model != "apertus8b",
                        )
                        self.assertEqual(
                            any("packing capacities" in blocker for blocker in plan["blockers"]),
                            False,
                        )
                        if model == "apertus8b":
                            self.assertIsNone(plan["packing_budgets"])
                        else:
                            self.assertEqual(plan["packing_budgets"], {
                                "train_mb_tokens": 131072,
                                "logprob_mb_tokens": 131072,
                            })
                        self.assertIn("afterok", plan["dependencies"])
                        self.assertEqual(plan["runtime_bindings"]["prepared_checkout"], plan["prepared_checkout"])
                        self.assertEqual(plan["runtime_bindings"]["edf_name"],
                                         f"nemo-rl-ifgym-{'apertus8b' if model == 'apertus8b' else 'chonk'}-rollouts")
                        for phase in plan["phases"]:
                            self.assertTrue(phase["train"].endswith("/train.jsonl"))
                            self.assertTrue(phase["validation"].endswith("/validation.jsonl"))

    def test_partial_final_batches_are_reported_and_small_phases_block(self):
        counts = {phase: {split: {"rows": rows} for split, rows in zip(
            ("train", "val", "test"), (998, 100, 100))} for phase in SOURCE_PHASES}
        counts["random"]["train"]["rows"] = 1001
        counts["correlated"]["train"]["rows"] = 1001
        for model, batch in (("apertus8b", 32), ("chonk-v3", 128)):
            mode = "debug" if model == "apertus8b" else "full"
            partition = "debug" if mode == "debug" else "preemptable"
            args = argparse.Namespace(model=model, mode=mode, dataset="full", output_root=Path("/tmp"),
                                      run_id="partial", dataset_root=Path("/tmp/raw"), account="infra01",
                                      partition=partition, phases=list(PHASES))
            plan = make_plan(args, counts, {"max_nodes": None, "job_seconds": 86400, "source": "fixture"})
            single, multi = plan["phases"]
            self.assertEqual((single["rows"], single["minimum_steps"], single["trained_rows"], single["dropped_rows"]),
                             (998, 998 // batch, (998 // batch) * batch, 998 % batch))
            self.assertEqual((multi["rows"], multi["minimum_steps"], multi["trained_rows"], multi["dropped_rows"]),
                             (2002, 2002 // batch, (2002 // batch) * batch, 2002 % batch))
            small = {name: {split: dict(value) for split, value in splits.items()} for name, splits in counts.items()}
            small["single"]["train"]["rows"] = batch - 1
            blocked = make_plan(args, small, {"max_nodes": None, "job_seconds": 86400, "source": "fixture"})
            self.assertTrue(any("fewer than one full batch" in blocker for blocker in blocked["blockers"]))

    def test_latest_ignores_unfinalized_and_rollout_directories(self):
        with tempfile.TemporaryDirectory() as root:
            for name in ("step_9", "step_10", "tmp_step_11", "rollouts", "step_bad"):
                (Path(root) / name).mkdir()
            self.assertEqual(latest_checkpoint(Path(root)).name, "step_10")

    def test_completed_phase_is_not_restarted(self):
        with tempfile.TemporaryDirectory() as root:
            plan = fixture_plan(root)
            completed_dir = Path(plan["run_dir"]) / "completed"
            checkpoint = Path(root) / "checkpoint"
            (checkpoint / "policy/weights").mkdir(parents=True)
            (checkpoint / "train_dataloader.pt").touch()
            atomic_json(checkpoint / "training_info.json", {"total_steps": 250})
            atomic_json(completed_dir / "single.json", {"total_steps": 250, "checkpoint": str(checkpoint)})
            self.assertFalse(validate_resume_order(["single", "multi"], ["single", "multi"], completed_dir))
            self.assertTrue(validate_resume_order(["single"], ["single", "multi"], completed_dir))
            with self.assertRaisesRegex(ValueError, "only append"):
                validate_resume_order(["single", "multi"], ["multi", "single"], completed_dir)
            phase, previous = select_phase(plan)
            self.assertEqual(phase["name"], "multi")
            self.assertEqual(previous["total_steps"], 250)
            overrides = phase_overrides(plan, phase, 250, "fixture-multi-j0002")
            self.assertFalse(any(value.startswith("grpo.max_num_steps=") for value in overrides))
            self.assertFalse(any(value.startswith("checkpointing.save_optimizer=") for value in overrides))
            self.assertFalse(any(value.startswith("data.shuffle=") for value in overrides))

    def test_async_resume_runtime_context_follows_observed_checkpoint_step(self):
        plan = fixture_plan("/tmp", "chonk-v3")
        overrides = phase_overrides(plan, plan["phases"][0], 0, "fixture", before_step=251)
        context = phase_runtime_context(plan, plan["phases"][0], 0, before_step=251)
        self.assertEqual((context["max_num_steps"], context["max_num_epochs"]), (252, 252))
        self.assertFalse(any(value.startswith("grpo.max_num_") for value in overrides))

    def test_megatron_scheduler_horizon_spans_debug_phases_and_extra_steps(self):
        plan = fixture_plan("/tmp", "chonk-v3", mode="debug", dataset="debug")
        first = phase_overrides(plan, plan["phases"][0], 0, "fixture")
        second = phase_overrides(plan, plan["phases"][1], 5, "fixture")
        resumed = phase_overrides(plan, plan["phases"][1], 5, "fixture", before_step=20)
        context = phase_runtime_context(plan, plan["phases"][1], 5, before_step=20)
        self.assertEqual(context["scheduler_horizon"], 21)
        self.assertTrue(all(not any(value.startswith("grpo.max_num_") for value in overrides)
                            for overrides in (first, second, resumed)))

    def test_checkpoint_retention_depends_on_curriculum_mode(self):
        full = fixture_plan("/tmp", "chonk-v3", mode="full")
        debug = fixture_plan("/tmp", "chonk-v3", mode="debug", dataset="debug")
        apertus = fixture_plan("/tmp", "apertus8b", mode="full")
        full_overrides = phase_overrides(full, full["phases"][0], 0, "fixture")
        debug_overrides = phase_overrides(debug, debug["phases"][0], 0, "fixture")
        apertus_overrides = phase_overrides(apertus, apertus["phases"][0], 0, "fixture")
        self.assertEqual(full["checkpoint_keep_top_k"], 0)
        self.assertEqual(debug["checkpoint_keep_top_k"], 0)
        self.assertEqual(apertus["checkpoint_keep_top_k"], 1)
        self.assertFalse(any(value.startswith("checkpointing.keep_top_k=") for value in
                             (full_overrides + debug_overrides + apertus_overrides)))

    def test_legacy_v1_manifest_keeps_static_batch_validation_and_phase_limits(self):
        plan = fixture_plan("/tmp", "apertus8b", mode="debug", dataset="debug")
        plan["version"] = 1
        overrides = phase_overrides(plan, plan["phases"][0], 0, "legacy")
        self.assertIn("grpo.num_prompts_per_step=32", overrides)
        self.assertIn("grpo.val_period=5", overrides)
        self.assertIn("grpo.max_num_steps=5", overrides)
        self.assertIn("grpo.max_num_epochs=1", overrides)

    def test_deadline_includes_loading_time(self):
        with patch.dict(os.environ, {"SLURM_JOB_END_TIME": "100000"}, clear=True):
            self.assertEqual(allocation_deadline({"save_margin_seconds": 1200}), 98800)
        with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(RuntimeError, "SLURM_JOB_END_TIME"):
            allocation_deadline({"save_margin_seconds": 1200})

    def test_allocation_context_survives_filtered_container_environment(self):
        with tempfile.TemporaryDirectory() as root:
            plan = {"run_dir": root, "save_margin_seconds": 1200}
            for directory in ("123-logs", "123-1-logs"):
                log = Path(root) / "slurm" / directory / "ray-driver.log"
                atomic_json(log.parent / "slurm-context.json", {"job_id": "123", "end_time": 100000})
                with patch.dict(os.environ, {}, clear=True), patch("training.os.readlink", return_value=str(log)):
                    self.assertEqual(allocation_context(plan), ("123", 98800))
            atomic_json(log.parent / "slurm-context.json", {"job_id": "456", "end_time": 100000})
            with patch.dict(os.environ, {}, clear=True), patch("training.os.readlink", return_value=str(log)):
                with self.assertRaises(ValueError):
                    allocation_context(plan)

    def test_continuation_has_afterok_dependency_and_preserves_script(self):
        with tempfile.TemporaryDirectory() as root:
            plan = fixture_plan(root)
            result = argparse.Namespace(stdout="Submitted batch job 456\n", stderr="")
            with patch("training.subprocess.run", return_value=result) as run:
                submit_next(plan, "/tmp/config.yaml", 2, "multi", "123")
            self.assertEqual(run.call_args.kwargs["env"]["DEPENDENCY"], "afterok:123")
            self.assertTrue(run.call_args.kwargs["env"]["SCRIPT"].endswith("/training.py"))
            self.assertEqual(run.call_args.kwargs["env"]["IFGYM_PHASE_MAX_STEPS"], "1000")
            self.assertEqual(run.call_args.kwargs["env"]["IFGYM_PHASE_MAX_EPOCHS"], "1")
            self.assertEqual(run.call_args.kwargs["env"]["IFGYM_SCHEDULER_HORIZON"], "3000")
            env = run.call_args.kwargs["env"]
            self.assertEqual(env["IFGYM_NEMO_RL_DIR"], plan["prepared_checkout"])
            self.assertEqual(env["IFGYM_PREPARED_CHECKOUT"], "1")
            self.assertEqual(env["IFGYM_EDF_NAME"], "nemo-rl-ifgym-apertus8b-rollouts")
            self.assertEqual(env["IFGYM_UV_VENV_DIR"], str(Path(root) / "gym-venv"))
            self.assertEqual((env["WANDB_PROJECT"], env["WANDB_ENTITY"]),
                             (plan["wandb_project"], plan["wandb_entity"]))
            self.assertEqual(env["WANDB_KEY_FILE"], "/users/tester/.wandb_api_key")
            self.assertEqual(env["PROJECTS_DIR"], plan["runtime_bindings"]["projects_dir"])
            self.assertEqual(env["NEMO_RL_DIR"], plan["prepared_checkout"])
            self.assertEqual(env["EDF_NAME"], "nemo-rl-ifgym-apertus8b-rollouts")
            self.assertIn(f"++env.nemo_gym.uv_venv_dir={Path(root) / 'gym-venv'}", run.call_args.args[0])
            self.assertIn("++ifgym_manifest=", " ".join(run.call_args.args[0]))
            record = json.loads(next((Path(plan["run_dir"]) / "submissions").glob("*.json")).read_text())
            self.assertEqual(record["job_id"], "456")
            with patch("training.subprocess.run") as repeated:
                submit_next(plan, "/tmp/config.yaml", 3, "multi", "123")
                repeated.assert_not_called()

    def test_continuation_submission_failure_persists_child_output(self):
        with tempfile.TemporaryDirectory() as root:
            plan = fixture_plan(root)
            failure = subprocess.CalledProcessError(1, "launch", output="out", stderr="scheduler denied")
            with patch("training.subprocess.run", side_effect=failure):
                with self.assertRaises(subprocess.CalledProcessError):
                    submit_next(plan, "/tmp/config.yaml", 2, "single", "123")
            logs = list((Path(plan["run_dir"]) / "submissions").glob("*.log"))
            self.assertEqual(len(logs), 1)
            self.assertIn("scheduler denied", logs[0].read_text())
            receipt = json.loads(logs[0].with_suffix(".failure.json").read_text())
            self.assertEqual(receipt["stderr"], "scheduler denied")

    def test_legacy_continuation_recovers_venv_from_checkpoint_config(self):
        import yaml
        with tempfile.TemporaryDirectory() as root:
            plan = fixture_plan(root, "chonk-v3")
            plan["version"] = 1
            plan.pop("runtime_bindings")
            plan["prepared_checkout"] = "/scratch/prepared-chonk/nemo-rl"
            checkpoint = Path(root) / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "config.yaml").write_text(yaml.safe_dump({
                "env": {"nemo_gym": {"uv_venv_dir": "/scratch/ifgym-venvs/legacy-run"}}
            }))
            with patch.dict(os.environ, {"HOME": "/users/tester", "USER": "tester"}, clear=True):
                bindings = continuation_runtime_bindings(plan, checkpoint)
            self.assertEqual(bindings["nemo_rl_dir"], "/scratch/prepared-chonk/nemo-rl")
            self.assertEqual(bindings["edf_name"], "nemo-rl-ifgym-chonk-rollouts")
            self.assertEqual(bindings["gym_venv_dir"], "/scratch/ifgym-venvs/legacy-run")

    def test_continuation_requires_recoverable_venv(self):
        with tempfile.TemporaryDirectory() as root:
            plan = fixture_plan(root)
            plan["runtime_bindings"].pop("gym_venv_dir")
            with patch.dict(os.environ, {}, clear=True), self.assertRaisesRegex(ValueError, "uv_venv_dir"):
                continuation_runtime_bindings(plan, None)
            with patch.dict(os.environ, {}, clear=True), patch("training.subprocess.run") as submit:
                with self.assertRaisesRegex(ValueError, "uv_venv_dir"):
                    submit_next(plan, "/tmp/config.yaml", 2, "single", "123")
            submit.assert_not_called()
            failure = Path(plan["run_dir"]) / "submissions/fixture-single-j0002.failure.json"
            self.assertEqual(json.loads(failure.read_text())["stderr"],
                             "cannot recover env.nemo_gym.uv_venv_dir for continuation; refusing launcher default")

    def test_clean_environment_recovers_new_plan_bindings_for_all_models(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {"USER": "tester"}, clear=True):
            for model, family in (("apertus8b", "apertus8b"), ("chonk-v3", "chonk")):
                checkout = str(Path(root) / f"{model}-checkout")
                plan = {"model": model, "run_dir": str(Path(root) / "runs" / model),
                        "prepared_checkout": checkout,
                        "runtime_bindings": {"prepared_checkout": checkout, "nemo_rl_dir": checkout,
                                             "projects_dir": str(Path(root) / "projects"),
                                             "edf_name": f"nemo-rl-ifgym-{family}-rollouts",
                                             "scratch": root, "gym_venv_dir": str(Path(root) / "gym-venv"),
                                             "wandb_key_file": "/users/emma/.wandb_api_key"}}
                with patch.dict(os.environ, {"HOME": "/root", "USER": "root"}, clear=True):
                    bindings = continuation_runtime_bindings(plan, None)
                self.assertEqual(bindings["nemo_rl_dir"], checkout)
                self.assertEqual(bindings["edf_name"], f"nemo-rl-ifgym-{family}-rollouts")
                self.assertEqual(bindings["gym_venv_dir"], str(Path(root) / "gym-venv"))
                self.assertEqual(bindings["wandb_key_file"], "/users/emma/.wandb_api_key")

    def test_phase_seed_preserves_policy_and_optimizer_and_resets_stream(self):
        import yaml
        with tempfile.TemporaryDirectory() as root:
            previous = Path(root) / "single/step_250"
            (previous / "policy/weights").mkdir(parents=True)
            (previous / "policy/optimizer").mkdir()
            (previous / "policy/optimizer/scheduler").write_text("unchanged scheduler")
            (previous / "train_dataloader.pt").write_bytes(b"old loader cursor")
            atomic_json(previous / "training_info.json", {"total_steps": 250, "current_step": 250,
                        "current_epoch": 1, "consumed_samples": 32000})
            (previous / "config.yaml").write_text(yaml.safe_dump({"data": {"train": {"dataset_name": "NemoGymDataset"}}}))
            grpo = types.ModuleType("nemo_rl.algorithms.grpo")
            for key in ("FRONTIER_ORDINAL_KEY", "RESUME_BASE_ORDINAL_KEY", "TRAINED_TASK_INDICES_KEY", "NEXT_NEMO_GYM_TASK_INDEX_KEY"):
                setattr(grpo, key, key)
            torch = types.ModuleType("torch")
            torch.save = lambda value, path: Path(path).write_text(json.dumps(value))
            modules = {"torch": torch, "nemo_rl": types.ModuleType("nemo_rl"),
                       "nemo_rl.algorithms": types.ModuleType("nemo_rl.algorithms"), "nemo_rl.algorithms.grpo": grpo}
            for async_mode in (True, False):
                with patch.dict(sys.modules, modules):
                    seed = seed_phase(previous, Path(root) / str(async_mode), async_mode=async_mode)
                info = json.loads((seed / "training_info.json").read_text())
                self.assertEqual(info["total_steps"], 250)
                self.assertEqual(info["current_step"], 250 if async_mode else 0)
                self.assertEqual(info["current_epoch"], 0)
                self.assertNotIn("ifgym_seen_rows", info)
                self.assertNotIn("ifgym_runtime_version", info)
                self.assertEqual((seed / "policy/optimizer/scheduler").read_text(), "unchanged scheduler")
                self.assertEqual((seed / "policy").resolve(), (previous / "policy").resolve())
                self.assertNotEqual(yaml.safe_load((seed / "config.yaml").read_text())["data"]["train"]["dataset_name"], "NemoGymDataset")
                self.assertFalse((seed / "replay_buffer.pt").exists())
                if async_mode:
                    state = json.loads((seed / "rollouts.pt").read_text())
                    self.assertEqual(state["FRONTIER_ORDINAL_KEY"], 0)


if __name__ == "__main__":
    unittest.main()
