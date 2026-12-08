from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import training
import workflow
from workflow import PHASES, SOURCE_PHASES, make_plan


def full_plan_fixture(directory: str) -> dict:
    counts = {
        name: {split: {"rows": rows} for split, rows in
               zip(("train", "val", "test"), (32000, 4000, 4000))}
        for name in SOURCE_PHASES
    }
    args = argparse.Namespace(
        model="chonk-v3", mode="full", dataset="full",
        output_root=Path(directory), run_id="native-checkpoint-fixture",
        dataset_root=Path(directory) / "raw", validation_file=None,
        account="in0138", partition="intTest", site="hangang",
        ordered_curriculum=True, phases=list(PHASES), rollout_save_interval=10,
        requested_job_seconds=72 * 3600,
    )
    config = {
        "cluster": {"num_nodes": 11, "gpus_per_node": 4},
        "grpo": {"num_prompts_per_step": 128, "num_generations_per_prompt": 16,
                 "val_period": 10, "async_grpo": {"enabled": True}},
        "checkpointing": {"enabled": True, "save_optimizer": True,
                          "save_period": 100, "keep_top_k": 1},
        "policy": {"max_total_sequence_length": 131072, "train_global_batch_size": 128,
                   "generation": {"max_new_tokens": 8192, "colocated": {"resources": {"num_nodes": 3}}},
                   "sequence_packing": {"enabled": True, "train_mb_tokens": 131072,
                                        "logprob_mb_tokens": 131072}},
        "data": {"shuffle": False, "num_workers": 0, "max_input_seq_length": None,
                 "train": {"dataset_name": "NemoGymDataset"},
                 "validation": {"dataset_name": "NemoGymDataset"}},
        "logger": {"wandb_enabled": True,
                   "wandb": {"log_nemo_gym_full_result_tables": True}},
        "env": {"should_log_nemo_gym_responses": False},
    }
    limits = {"max_nodes": None, "job_seconds": None, "source": "fixture"}
    with patch.dict(os.environ, {"IFGYM_CHONK_MODEL_DIR": "/scratch/tester/models/chonk-v3"}), \
            patch("workflow.effective_config", return_value=config):
        return make_plan(args, counts, limits)


class NativeCheckpointingTests(unittest.TestCase):
    def test_expandable_cuda_segments_are_enabled_only_for_hangang_chonk(self):
        allocator = '++policy.megatron_cfg.env_vars.PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"'
        with tempfile.TemporaryDirectory() as directory:
            plan = full_plan_fixture(directory)
            for version in (1, 2):
                for site in ("hangang", "alps"):
                    for model in ("chonk-v3", "apertus8b"):
                        with self.subTest(version=version, site=site, model=model):
                            plan.update(version=version, site=site, model=model)
                            overrides = training.phase_overrides(plan, plan["phases"][0], 0, "smoke")
                            self.assertEqual(overrides.count(allocator),
                                             int(site == "hangang" and model != "apertus8b"))

    def test_training_uses_native_five_step_fault_tolerance_and_optimizer_state(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = full_plan_fixture(directory)
            phase = plan["phases"][0]
            self.assertEqual(plan["checkpoint_retention_scope"], "run")
            self.assertEqual(plan["rollout_save_interval"], 10)
            self.assertEqual(plan["nodes"], 11)
            self.assertEqual(phase["name"], "single")
            self.assertEqual(phase["rows"], 32000)
            self.assertGreater(phase["minimum_steps"], 1)
            overrides = training.phase_overrides(plan, phase, start_step=0, job_name="smoke")
        self.assertIn("checkpointing.save_optimizer=true", overrides)
        self.assertIn("checkpointing.keep_top_k=0", overrides)
        self.assertIn("++checkpointing.ft_keep_latest_k=2", overrides)
        self.assertIn("++checkpointing.ft_save_period=5", overrides)
        self.assertFalse(any("checkpoint_safety" in value for value in overrides))

    def test_workflow_launch_captures_full_run_arguments_without_submitting(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = full_plan_fixture(directory)
            plan["qos"] = "highprio2"
            Path(plan["run_dir"]).mkdir(parents=True)
            captured = {}

            def capture(command, **kwargs):
                captured["command"] = command
                captured["env"] = kwargs["env"]
                Path(kwargs["env"]["JOB_ID_FILE"]).write_text("4242\n")

            with patch("workflow.subprocess.run", side_effect=capture) as submit:
                workflow.launch(plan)

            self.assertEqual(submit.call_count, 1)
            self.assertEqual(captured["command"][0], "bash")
            self.assertIn("chonk-v3", captured["command"])
            self.assertIn("checkpointing.save_optimizer=true", captured["command"])
            self.assertIn("checkpointing.keep_top_k=0", captured["command"])
            self.assertIn("++checkpointing.ft_keep_latest_k=2", captured["command"])
            self.assertIn("++checkpointing.ft_save_period=5", captured["command"])
            self.assertEqual(captured["env"]["SITE"], "hangang")
            self.assertEqual(captured["env"]["ACCOUNT"], "in0138")
            self.assertEqual(captured["env"]["QOS"], "highprio2")
            self.assertEqual(captured["env"]["JOB_TIME"], "3-00:00:00")

    def test_native_manager_retains_two_completed_saves_and_resumes_full_state(self):
        try:
            from nemo_rl.utils.checkpoint import CheckpointManager
        except ModuleNotFoundError as error:
            self.skipTest(f"native checkpoint test requires the NeMo-RL runtime: {error.name}")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoints"
            config = {
                "checkpoint_dir": str(root),
                "metric_name": None,
                "higher_is_better": True,
                "keep_top_k": 0,
                "save_period": 100,
                "ft_keep_latest_k": 2,
                "ft_save_period": 5,
                "save_optimizer": True,
            }
            manager = CheckpointManager(config)

            def write(step):
                pending = Path(manager.init_tmp_checkpoint(step, {"total_steps": step}))
                (pending / "policy" / "weights").mkdir(parents=True)
                (pending / "policy" / "weights" / "tiny.bin").write_bytes(b"w")
                (pending / "policy" / "optimizer").mkdir()
                (pending / "policy" / "optimizer" / "tiny.bin").write_bytes(b"o")
                (pending / "train_dataloader.pt").write_bytes(b"loader-state")
                (pending / "rollouts.pt").write_bytes(b"rollout-state")
                (pending / "replay_buffer.pt").write_bytes(b"replay-state")
                return pending

            with patch.dict(os.environ, {"PATH": ""}):
                first = write(1)
                manager.finalize_checkpoint(first)
                second = write(2)
                manager.finalize_checkpoint(second)
                third = write(3)
                self.assertEqual(len(list(root.iterdir())), 3)
                manager.finalize_checkpoint(third)
                self.assertEqual(sorted(path.name for path in root.iterdir()), ["step_2", "step_3"])
                self.assertEqual(manager.get_latest_checkpoint_path(), str(root / "step_3"))
                weights, optimizer = manager.get_resume_paths(root / "step_3")
                self.assertEqual(weights, root / "step_3" / "policy" / "weights")
                self.assertEqual(optimizer, root / "step_3" / "policy" / "optimizer")
                self.assertEqual((optimizer / "tiny.bin").read_bytes(), b"o")
                self.assertEqual((root / "step_3" / "train_dataloader.pt").read_bytes(), b"loader-state")
                self.assertEqual((root / "step_3" / "rollouts.pt").read_bytes(), b"rollout-state")
                self.assertEqual((root / "step_3" / "replay_buffer.pt").read_bytes(), b"replay-state")
                manager.shutdown()

            resumed = CheckpointManager(config)
            self.assertEqual(resumed.get_latest_checkpoint_path(), str(root / "step_3"))
            self.assertEqual(resumed.ft_keep_latest_k, 2)
            resumed.shutdown()


if __name__ == "__main__":
    unittest.main()
