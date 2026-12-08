from __future__ import annotations

from types import SimpleNamespace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
import runtime


class RuntimeHelpersTests(unittest.TestCase):
    def test_loader_hook_preserves_train_and_validation_drop_last(self):
        class Loader:
            def __init__(self, *args, **kwargs):
                self.kwargs = kwargs

        module = SimpleNamespace(StatefulDataLoader=Loader)
        runtime._patch_loader(module)
        train = module.StatefulDataLoader("train", batch_size=128, drop_last=True)
        validation = module.StatefulDataLoader("validation", batch_size=128, drop_last=False)
        default = module.StatefulDataLoader("validation", batch_size=128)
        self.assertTrue(train.kwargs["drop_last"])
        self.assertFalse(validation.kwargs["drop_last"])
        self.assertFalse(default.kwargs["drop_last"])

    def test_scheduler_hook_transfers_explicit_yaml_binding_after_config_validation(self):
        observed = {}

        def setup(config):
            observed.update(config.policy["megatron_cfg"]["scheduler"])
            return "setup-called"

        module = SimpleNamespace(setup=setup)
        runtime._patch_scheduler_setup(module, None, scheduler_from_config=True)
        config = SimpleNamespace(
            policy={"megatron_cfg": {"enabled": True, "scheduler": {"lr_warmup_iters": 0}}},
            __pydantic_extra__={"ifgym": {"scheduler": {
                "lr_decay_iters": 123, "use_checkpoint_opt_param_scheduler": False,
            }}},
        )
        self.assertEqual(module.setup(config), "setup-called")
        self.assertEqual(observed["lr_decay_iters"], 123)
        self.assertFalse(observed["use_checkpoint_opt_param_scheduler"])
        self.assertEqual(observed["lr_warmup_iters"], 0)

    def test_legacy_scheduler_hook_retains_version_one_horizon(self):
        for horizon in (15, 15, 21):
            observed = {}

            def setup(config):
                observed.update(config.policy["megatron_cfg"]["scheduler"])
                return "setup-called"

            module = SimpleNamespace(setup=setup)
            runtime._patch_scheduler_setup(module, horizon)
            config = SimpleNamespace(
                policy={"megatron_cfg": {"enabled": True, "scheduler": {"lr_warmup_iters": 0}}}
            )
            self.assertEqual(module.setup(config), "setup-called")
            self.assertEqual(observed["lr_decay_iters"], horizon)
            self.assertTrue(observed["use_checkpoint_opt_param_scheduler"])
            self.assertEqual(observed["lr_warmup_iters"], 0)

    def test_scheduler_hook_requires_declared_yaml_binding_for_new_plan(self):
        module = SimpleNamespace(setup=lambda config: None)
        runtime._patch_scheduler_setup(module, None, scheduler_from_config=True)
        config = SimpleNamespace(
            policy={"megatron_cfg": {"enabled": True, "scheduler": {}}},
            __pydantic_extra__={},
        )
        with self.assertRaisesRegex(RuntimeError, "ifgym.scheduler"):
            module.setup(config)

    def test_scheduler_hook_rejects_missing_megatron_setup_config(self):
        module = SimpleNamespace(setup=lambda config: None)
        runtime._patch_scheduler_setup(module, 15)
        with self.assertRaises(RuntimeError):
            module.setup(SimpleNamespace(policy={"megatron_cfg": {"enabled": False}}))

    def test_install_leaves_native_checkpoint_methods_untouched(self):
        class Manager:
            def init_tmp_checkpoint(self, *args, **kwargs):
                return args, kwargs

        original = Manager.init_tmp_checkpoint
        module = SimpleNamespace(CheckpointManager=Manager, StatefulDataLoader=None)
        runtime.install(module)
        self.assertIs(Manager.init_tmp_checkpoint, original)
        self.assertFalse(hasattr(module, "_ifgym_recovery_save_due"))

    def test_sparse_rollout_interval_keeps_only_requested_payloads(self):
        self.assertTrue(runtime.save_rollout_payload("train_weights4.jsonl", 5))
        self.assertFalse(runtime.save_rollout_payload("train_weights2.jsonl", 5))
        self.assertFalse(runtime.save_rollout_payload("train_data_step3.jsonl", 0))


if __name__ == "__main__":
    unittest.main()
