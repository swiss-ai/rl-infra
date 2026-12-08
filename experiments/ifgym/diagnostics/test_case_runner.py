# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for the bounded context diagnostic."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import tempfile
import unittest


PATH = Path(__file__).with_name("case_runner.py")
SPEC = importlib.util.spec_from_file_location("ifgym_case_runner_test", PATH)
assert SPEC is not None and SPEC.loader is not None
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


class CaseRunnerTests(unittest.TestCase):
    def test_case_matrix_holds_shared_settings_and_changes_only_diagnostic_axes(self):
        self.assertEqual(set(runner.CASES), {"16k-pack32k", "32k-pack32k", "32k-pack16k", "32k-sdpa"})
        output = Path("/tmp/ifgym-case")
        sixteen = runner.case_overrides("16k-pack32k", output)
        thirtytwo = runner.case_overrides("32k-pack32k", output)
        for invariant in (
            "grpo.max_num_steps=1",
            "grpo.max_num_epochs=1",
            "grpo.num_prompts_per_step=32",
            "grpo.num_generations_per_prompt=16",
            "grpo.val_at_start=false",
            "grpo.val_at_end=false",
            "grpo.val_period=0",
            "policy.generation.max_new_tokens=2048",
            "data.shuffle=false",
            "logger.wandb_enabled=true",
        ):
            self.assertIn(invariant, sixteen)
            self.assertIn(invariant, thirtytwo)
        self.assertIn("policy.max_total_sequence_length=16384", sixteen)
        self.assertIn("policy.max_total_sequence_length=32768", thirtytwo)
        self.assertIn("++policy.sequence_packing.train_mb_tokens=32768", sixteen)
        self.assertIn("++policy.sequence_packing.train_mb_tokens=32768", thirtytwo)

    def test_packing_and_sdpa_controls_are_explicit(self):
        smaller_pack = runner.case_overrides("32k-pack16k", Path("/tmp/a"))
        sdpa = runner.case_overrides("32k-sdpa", Path("/tmp/b"))
        self.assertIn("++policy.sequence_packing.train_mb_tokens=16384", smaller_pack)
        self.assertIn("++policy.sequence_packing.logprob_mb_tokens=16384", smaller_pack)
        self.assertIn("++policy.sequence_packing.enabled=false", sdpa)
        self.assertIn("++policy.automodel_kwargs.attn_implementation=sdpa", sdpa)

    def test_caller_debug_overrides_are_kept_before_fixed_case_settings(self):
        values = runner.case_overrides("16k-pack32k", Path("/tmp/a"), ["data.train.data_path=/debug/train.jsonl"])
        self.assertEqual(values[0], "data.train.data_path=/debug/train.jsonl")
        self.assertEqual(values[-1], "++policy.sequence_packing.algorithm=modified_first_fit_decreasing")

    def test_fixed_settings_hash_ignores_only_context_packing_backend_and_output_paths(self):
        common = {
            "policy": {
                "max_total_sequence_length": 16384,
                "sequence_packing": {"enabled": True, "train_mb_tokens": 32768, "algorithm": "modified_first_fit_decreasing"},
                "automodel_kwargs": {"attn_implementation": "flash_attention_2", "use_liger_kernel": False},
                "generation": {"vllm_cfg": {"max_model_len": 16384}, "max_new_tokens": 2048},
                "optimizer": {"lr": 1e-6},
            },
            "logger": {"log_dir": "/case-a"},
            "checkpointing": {"checkpoint_dir": "/case-a"},
            "grpo": {"max_num_steps": 1},
        }
        changed = {
            "policy": {
                "max_total_sequence_length": 32768,
                "sequence_packing": {"enabled": False},
                "automodel_kwargs": {"attn_implementation": "sdpa", "use_liger_kernel": False},
                "generation": {"vllm_cfg": {"max_model_len": 32768}, "max_new_tokens": 2048},
                "optimizer": {"lr": 1e-6},
            },
            "logger": {"log_dir": "/case-b"},
            "checkpointing": {"checkpoint_dir": "/case-b"},
            "grpo": {"max_num_steps": 1},
        }
        self.assertEqual(runner.fixed_settings_hash(common), runner.fixed_settings_hash(changed))
        changed["policy"]["optimizer"]["lr"] = 2e-6
        self.assertNotEqual(runner.fixed_settings_hash(common), runner.fixed_settings_hash(changed))

    def test_cache_manifest_rejects_mismatched_settings_and_corrupted_cache(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "rollout.pt"
            manifest = Path(directory) / "rollout.pt.json"
            cache.write_bytes(b"cached rollout")
            digest = runner._sha256(cache)
            runner.write_cache_manifest(manifest, fixed_hash="settings-a", cache_hash=digest)
            runner.verify_cache_manifest(cache, manifest, "settings-a")
            with self.assertRaisesRegex(ValueError, "fixed settings"):
                runner.verify_cache_manifest(cache, manifest, "settings-b")
            cache.write_bytes(b"changed rollout")
            with self.assertRaisesRegex(ValueError, "checksum"):
                runner.verify_cache_manifest(cache, manifest, "settings-a")

    def test_pack_algorithm_is_not_removed_from_replay_settings_hash(self):
        config_a = {"policy": {"sequence_packing": {"enabled": True, "train_mb_tokens": 32768,
                                                        "algorithm": "modified_first_fit_decreasing"}}}
        config_b = {"policy": {"sequence_packing": {"enabled": True, "train_mb_tokens": 32768,
                                                        "algorithm": "first_fit_decreasing"}}}
        self.assertNotEqual(runner.fixed_settings_hash(config_a), runner.fixed_settings_hash(config_b))

    def test_removing_only_attention_override_does_not_leave_empty_config_section(self):
        no_override = {"policy": {}}
        sdpa_case = {"policy": {"automodel_kwargs": {"attn_implementation": "sdpa"}}}
        self.assertEqual(runner.fixed_settings_hash(no_override), runner.fixed_settings_hash(sdpa_case))

    def test_context_interpolations_are_normalized_but_other_settings_remain_hashed(self):
        case_a = {
            "grpo": {"reward_shaping": {"max_response_length": 16384, "enabled": False}},
            "policy": {
                "dynamic_batching": {"train_mb_tokens": 16384, "logprob_mb_tokens": 32768, "enabled": False},
                "generation": {"mcore_generation_config": {"max_model_len": 16384, "temperature": 1.0}},
            },
        }
        case_b = {
            "grpo": {"reward_shaping": {"max_response_length": 32768, "enabled": False}},
            "policy": {
                "dynamic_batching": {"train_mb_tokens": 32768, "logprob_mb_tokens": 65536, "enabled": False},
                "generation": {"mcore_generation_config": {"max_model_len": 32768, "temperature": 1.0}},
            },
        }
        self.assertEqual(runner.fixed_settings_hash(case_a), runner.fixed_settings_hash(case_b))
        case_b["policy"]["dynamic_batching"]["enabled"] = True
        self.assertNotEqual(runner.fixed_settings_hash(case_a), runner.fixed_settings_hash(case_b))


if __name__ == "__main__":
    unittest.main()
