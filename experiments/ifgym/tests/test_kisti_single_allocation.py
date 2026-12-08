"""CPU-only checks for KISTI phase boundaries and sparse payload logging."""
from pathlib import Path
import copy
import json
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import runtime
import training
import workflow


class StoragePreflightTests(unittest.TestCase):
    def test_numeric_quota_including_exceeded_marker_and_wrapped_path(self):
        quota = workflow.quota_snapshot('/scratch\n 100* 200 200 - 30 40 40 -', '/scratch')
        self.assertEqual(quota['free_bytes'], 100 * 1024)
        self.assertEqual(quota['free_files'], 10)
        with self.assertRaises(ValueError):
            workflow.quota_snapshot('unavailable', '/scratch')

    def test_archive_and_inode_shortfalls_are_blockers_before_submission(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 16106676480}}))
            plan = {'model_path': directory, 'phases': [{}, {}], 'account': 'in0138',
                    'setup_inode_budget': 100, 'blockers': []}
            scratch = Mock(stdout='/scratch 100 999999999999 999999999999 - 4999990 5000000 5000000 -')
            archive = Mock(stdout='/appsdata 21420287400 21474836480 21474836480 - 3220511 5000000 5000000 -')
            with patch('workflow.subprocess.run', side_effect=[scratch, archive]):
                result = workflow.check_hangang_storage(plan)
            self.assertEqual(len(plan['blockers']), 2)
            self.assertTrue(any('/appsdata' in value for value in plan['blockers']))
            self.assertTrue(any('inodes' in value for value in plan['blockers']))
            self.assertGreater(result['required_checkpoint_bytes_per_run'], 180 * 2**30 - 1)

    def test_unavailable_quota_is_a_blocker(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 1000}}))
            plan = {'model_path': directory, 'phases': [{}], 'account': 'in0138',
                    'setup_inode_budget': 100, 'blockers': []}
            with patch('workflow.subprocess.run', side_effect=OSError('lfs unavailable')):
                workflow.check_hangang_storage(plan)
            self.assertEqual(len(plan['blockers']), 2)

    def test_fresh_rolling_run_budgets_two_saves_and_one_in_flight_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 1000}}))
            plan = {'model_path': directory, 'phases': [{}, {}], 'account': 'in0138',
                    'checkpoint_retention_scope': 'run', 'checkpoint_keep_latest': 2,
                    'execution_phase': {'checkpoint_dir': str(Path(directory) / 'checkpoints')},
                    'setup_inode_budget': 100, 'blockers': []}
            # 25 KiB is below the three-slot native save allowance.
            scratch = Mock(stdout='/scratch 0 15 15 - 0 1000 1000 -')
            archive = Mock(stdout='/appsdata 0 1000 1000 - 0 1000 1000 -')
            with patch('workflow.subprocess.run', side_effect=[scratch, archive]):
                result = workflow.check_hangang_storage(plan)
            self.assertEqual(result['checkpoint_write_slots'], 3)
            self.assertEqual(result['checkpoint_bytes_per_write'], 8400)
            self.assertEqual(result['required_free_checkpoint_bytes'], 25200)
            self.assertEqual(result['required_checkpoint_bytes_per_run'], 25200)
            self.assertEqual(len(plan['blockers']), 1)
            self.assertIn('/scratch', plan['blockers'][0])

    def test_two_finalized_checkpoints_reserve_one_transient_native_save_slot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 1000}}))
            checkpoint_root = root / 'checkpoints'
            for step in (5, 10):
                checkpoint = checkpoint_root / f'step_{step}'
                (checkpoint / 'policy/weights').mkdir(parents=True)
                (checkpoint / 'training_info.json').write_text(json.dumps({'total_steps': step}))
                for name in ('config.yaml', 'train_dataloader.pt', 'rollouts.pt', 'replay_buffer.pt'):
                    (checkpoint / name).write_text('{}')
            # Native temporary saves use tmp_step_* and do not consume finalized capacity.
            (checkpoint_root / 'tmp_step_15').mkdir()
            plan = {'model_path': directory, 'phases': [{}, {}], 'account': 'in0138',
                    'checkpoint_retention_scope': 'run', 'checkpoint_keep_latest': 2,
                    'execution_phase': {'checkpoint_dir': str(checkpoint_root)},
                    'async_mode': True, 'setup_inode_budget': 100, 'blockers': []}
            scratch = Mock(stdout='/scratch 0 100 100 - 0 1000 1000 -')
            archive = Mock(stdout='/appsdata 0 1000 1000 - 0 1000 1000 -')
            with patch('workflow.subprocess.run', side_effect=[scratch, archive]):
                result = workflow.check_hangang_storage(plan)
            self.assertEqual(result['retained_finalized_checkpoints'], 2)
            self.assertEqual(result['required_free_checkpoint_bytes'], 8400)
            self.assertEqual(result['required_checkpoint_bytes_per_run'], 25200)
            self.assertEqual(plan['blockers'], [])

    def test_resume_checkpoint_symlinks_fail_before_quota_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 1000}}))
            checkpoint_root = root / 'checkpoints'
            checkpoint_root.mkdir()
            (checkpoint_root / 'step_5').symlink_to(root, target_is_directory=True)
            plan = {'model_path': directory, 'phases': [{}, {}], 'account': 'in0138',
                    'checkpoint_retention_scope': 'run', 'checkpoint_keep_latest': 2,
                    'execution_phase': {'checkpoint_dir': str(checkpoint_root)},
                    'setup_inode_budget': 100, 'blockers': []}
            with patch('workflow.subprocess.run') as quota:
                with self.assertRaisesRegex(ValueError, 'symlinks'):
                    workflow.check_hangang_storage(plan)
            quota.assert_not_called()

    def test_explicit_final_only_reserves_one_full_state_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / 'model.safetensors.index.json').write_text(
                json.dumps({'metadata': {'total_size': 1000}}))
            plan = {'model_path': directory, 'phases': [{}, {}], 'account': 'in0138',
                    'final_checkpoint_only': True, 'setup_inode_budget': 100, 'blockers': []}
            scratch = Mock(stdout='/scratch 0 1000 1000 - 0 1000 1000 -')
            archive = Mock(stdout='/appsdata 0 1000 1000 - 0 1000 1000 -')
            with patch('workflow.subprocess.run', side_effect=[scratch, archive]):
                result = workflow.check_hangang_storage(plan)
            self.assertEqual(result['checkpoint_write_slots'], 1)
            self.assertEqual(result['required_checkpoint_bytes_per_run'], 8400)
            self.assertEqual(plan['blockers'], [])


class RecoveryResumeSafetyTests(unittest.TestCase):
    def fixture(self):
        return {'checkpoint_retention_scope': 'run', 'checkpoint_keep_latest': 2,
                'training_config_sha256': 'recipe-hash', 'model_path': '/models/original',
                'prepared_checkout': '/runtime/original', 'nodes': 12, 'gpus_per_node': 4,
                'async_mode': True, 'ordered_curriculum': True,
                'packing_budgets': {'train_mb_tokens': 16384, 'logprob_mb_tokens': 16384},
                'execution_phase': {'checkpoint_dir': '/run/checkpoints/curriculum'},
                'runtime_bindings': {'projects_dir': '/projects', 'nemo_rl_dir': '/runtime/original',
                                     'ifgym_root': '/code/ifgym', 'edf_name': 'original-edf',
                                     'container_identity': {'path': '/image', 'size': 12, 'mtime_ns': 1},
                                     'gym_venv_dir': '/validated/gym'}}

    def test_identical_resume_keeps_saved_validated_runtime_environment(self):
        saved = self.fixture()
        requested = copy.deepcopy(saved)
        requested['runtime_bindings']['gym_venv_dir'] = None
        workflow.validate_recovery_resume(saved, requested)
        self.assertEqual(requested['runtime_bindings'], saved['runtime_bindings'])
        self.assertEqual(requested['runtime_bindings']['gym_venv_dir'], '/validated/gym')

    def test_resume_rejects_model_recipe_runtime_and_execution_root_drift(self):
        saved = self.fixture()
        changes = [
            ('model_path', '/models/different'), ('training_config_sha256', 'different-hash'),
            ('nodes', 9), ('packing_budgets', {'train_mb_tokens': 32768}),
            ('execution_phase', {'checkpoint_dir': '/other/checkpoints/curriculum'}),
            ('runtime_bindings', dict(saved['runtime_bindings'], edf_name='different-edf')),
        ]
        for key, changed in changes:
            with self.subTest(key=key):
                requested = copy.deepcopy(saved)
                requested[key] = changed
                with self.assertRaisesRegex(ValueError, 'resume configuration changed'):
                    workflow.validate_recovery_resume(saved, requested)

    def test_old_phase_layout_resume_has_no_new_setup_restrictions(self):
        requested = {'model_path': '/changed'}
        workflow.validate_recovery_resume({'checkpoint_retention_scope': 'phase'}, requested)
        self.assertEqual(requested, {'model_path': '/changed'})


class SparsePayloadTests(unittest.TestCase):
    def test_disabled_debug_payloads_keep_metrics_even_at_step_zero(self):
        class Logger:
            log_batched_dict_as_jsonl = Mock()
            log_metrics = Mock()
        dump, metrics = Logger.log_batched_dict_as_jsonl, Logger.log_metrics
        runtime._patch_rollout_logger(Logger, 0)
        logger = Logger()
        for step in (0, 1, 10):
            logger.log_batched_dict_as_jsonl({}, 'train_data_step%d.jsonl' % step)
            logger.log_batched_dict_as_jsonl({}, 'val_data_step%d.jsonl' % step)
            logger.log_metrics({'reward': 1, 'agent/full_result': 'payload'}, step)
            self.assertEqual(metrics.call_args.args[1], {'reward': 1})
        logger.log_metrics(metrics={'reward': 2, 'agent/full_result': 'payload'}, step=11,
                           prefix='train', step_metric='step', step_finished=True)
        self.assertEqual(metrics.call_args.args[1], {'reward': 2})
        self.assertTrue(metrics.call_args.kwargs['step_finished'])
        dump.assert_not_called()

    def test_training_weight_version_and_completed_step_use_same_interval(self):
        for filename in ("train_weights9.jsonl", "train_data_step10.jsonl",
                         "validation_step10.jsonl", "val_data_step0.jsonl"):
            self.assertTrue(runtime.save_rollout_payload(filename, 10), filename)
        for filename in ("train_weights0.jsonl", "train_data_step9.jsonl",
                         "validation_step5.jsonl", "val_data_step15.jsonl"):
            self.assertFalse(runtime.save_rollout_payload(filename, 10), filename)
        self.assertTrue(runtime.save_rollout_payload("diagnostics.jsonl", 10))
        for name in ('train_data_step1.jsonl', 'val_data_step0.jsonl', 'train_weights0.jsonl'):
            self.assertFalse(runtime.save_rollout_payload(name, 0))
        with self.assertRaises(ValueError):
            runtime.save_rollout_payload("train_data_step1.jsonl", -1)

    def test_sparse_logger_preserves_metrics_and_unrelated_diagnostics(self):
        class Logger:
            log_batched_dict_as_jsonl = Mock()
            log_metrics = Mock()

        dump, metrics = Logger.log_batched_dict_as_jsonl, Logger.log_metrics
        runtime._patch_rollout_logger(Logger, 10)
        logger = Logger()
        logger.log_batched_dict_as_jsonl({}, "train_data_step1.jsonl")
        dump.assert_not_called()
        logger.log_batched_dict_as_jsonl({}, "train_data_step10.jsonl")
        logger.log_batched_dict_as_jsonl({}, "diagnostics.jsonl")
        self.assertEqual(dump.call_count, 2)
        logger.log_metrics({"reward": 0.5, "full_result/task": "large"}, 1, prefix="train")
        self.assertEqual(metrics.call_args.args[1], {"reward": 0.5})
        logger.log_metrics({"reward": 0.5, "full_result/task": "large"}, 10, prefix="train")
        self.assertIn("full_result/task", metrics.call_args.args[1])


class SingleAllocationTests(unittest.TestCase):
    def test_ordered_stream_preserves_phase_batch_boundaries_without_handoff_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            phases = []
            for name, rows, trained in [('single', ['s0', 's1', 'drop'], 2),
                                        ('multi', ['r0', 'c0', 'r1', 'c1', 'drop'], 4)]:
                train, val = root / (name + '-train'), root / (name + '-val')
                train.write_text('\n'.join(rows) + '\n')
                val.write_text(name + '-val\n')
                phases.append({'name': name, 'train': str(train), 'validation': str(val),
                               'trained_rows': trained, 'validation_rows': 1})
            execution = {'name': 'curriculum', 'train': str(root / 'combined-train'),
                         'validation': str(root / 'combined-val')}
            plan = {'run_dir': directory, 'phases': phases, 'execution_phase': execution,
                    'wrapped_inventory': {}}
            workflow.prepare_ordered_curriculum(plan)
            self.assertEqual((root / 'combined-train').read_text().splitlines(),
                             ['s0', 's1', 'r0', 'c0', 'r1', 'c1'])
            self.assertEqual((root / 'combined-val').read_text().splitlines(), ['single-val', 'multi-val'])
            self.assertEqual(training.select_phase(plan), (execution, None))
            self.assertEqual(len(plan['wrapped_inventory']), 2)

    def test_final_only_disables_periodic_checkpoints_and_detailed_tables(self):
        phase = {'train': '/train', 'validation': '/val', 'checkpoint_dir': '/final',
                 'minimum_steps': 15, 'target_step': 15}
        plan = {'version': 3, 'model': 'apertus8b', 'run_dir': '/run', 'run_id': 'fixture', 'model_path': '/model',
                'wandb_project': 'test', 'wandb_entity': 'test', 'async_mode': False,
                'phases': [phase], 'final_checkpoint_only': True, 'rollout_save_interval': 0}
        values = training.phase_overrides(plan, phase, 0, 'curriculum')
        self.assertIn('checkpointing.save_period=2147483647', values)
        self.assertFalse(any('ft_save_period' in value for value in values))
        self.assertIn('++logger.wandb.log_nemo_gym_full_result_tables=false', values)

    def test_kisti_eager_vllm_is_a_typed_config_override(self):
        phase = {'train': '/train', 'validation': '/val', 'checkpoint_dir': '/final',
                 'minimum_steps': 15, 'target_step': 15}
        plan = {'version': 3, 'model': 'apertus8b', 'run_dir': '/run', 'run_id': 'fixture', 'model_path': '/model',
                'wandb_project': 'test', 'wandb_entity': 'test', 'async_mode': False,
                'phases': [phase], 'eager_vllm': True}
        values = training.phase_overrides(plan, phase, 0, 'single')
        self.assertIn('policy.generation.vllm_cfg.enforce_eager=true', values)

    def test_reusable_environment_overrides_follow_helper_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / 'plan.json'
            plan = {'site': 'hangang', 'model': 'chonk-12n', 'nodes': 12, 'gpus_per_node': 4,
                    'reusable_gym_environment': True, 'runtime_bindings': {}}
            helper = Mock(return_value=Path('/scratch/user/nemo-rl-apertus2/ifgym-venvs/fingerprint'))
            fake_module = SimpleNamespace(prepare_reusable_gym_environment=helper)
            with patch.dict(sys.modules, {'kisti_environment': fake_module}), \
                    patch.dict('os.environ', {'IFGYM_KISTI_GPU_JOB': '0'}):
                values = training.prepare_reusable_environment_overrides(
                    plan, '/container/config.yaml', manifest, '12345')
                self.assertEqual(os.environ['IFGYM_KISTI_GPU_JOB'], '1')
            helper.assert_called_once_with(plan, '/container/config.yaml')
            self.assertEqual(values, [
                '++env.nemo_gym.uv_venv_dir=/scratch/user/nemo-rl-apertus2/ifgym-venvs/fingerprint',
                '++env.nemo_gym.skip_venv_if_present=true',
            ])
            self.assertEqual(json.loads(manifest.read_text())['runtime_bindings']['gym_venv_dir'],
                             str(helper.return_value))

    def test_reusable_environment_rejects_non_gpu_plan_before_helper(self):
        plan = {'site': 'hangang', 'model': 'chonk-12n', 'nodes': 12, 'gpus_per_node': 0,
                'reusable_gym_environment': True}
        with self.assertRaisesRegex(ValueError, 'GPU allocation'):
            training.prepare_reusable_environment_overrides(plan, '/config.yaml', Path('/unused'), '12345')

    def test_multi_paths_replace_inherited_single_phase_paths(self):
        keys = ('data.train.data_path', 'data.validation.data_path',
                'checkpointing.checkpoint_dir', 'logger.log_dir', 'env.rollout_dir')
        old = ['training.py', '--config', 'recipe.yaml', '++ifgym_manifest=plan.json']
        old += [key + '=/single' for key in keys]
        updated = training.replace_phase_overrides(old, [key + '=/multi' for key in keys])
        self.assertEqual(updated[:3], ['training.py', '--config', 'recipe.yaml'])
        self.assertFalse(any('ifgym_manifest' in value or '=/single' in value for value in updated))
        for key in keys:
            self.assertEqual(sum(value.startswith(key + '=') for value in updated), 1)
            self.assertIn(key + '=/multi', updated)

    def test_archive_approval_records_destination_without_submitting(self):
        with tempfile.TemporaryDirectory() as directory:
            plan = {"run_dir": directory, "run_id": "test", "archive_requires_approval": True,
                    "archive_root": "/appsdata/test/ifgym/runs", "site": "hangang", "account": "in0138"}
            with patch("training.subprocess.run") as submit:
                training.submit_archive(plan, "123")
            submit.assert_not_called()
            receipt = json.loads((Path(directory) / "submissions/archive.json").read_text())
            self.assertEqual(receipt["status"], "awaiting_approval")
            self.assertEqual(receipt["destination"], "/appsdata/test/ifgym/runs/test")

    def run_driver(self, phases, side_effect=None):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        plan = {"run_dir": directory.name, "phases": [{"name": "single"}, {"name": "multi"}]}
        with patch("training.allocation_context", return_value=("123", 100)), \
                patch("training.time.time", return_value=0), \
                patch("training.select_phase", side_effect=phases), \
                patch("training.subprocess.run", side_effect=side_effect) as run, \
                patch("training.submit_archive") as archive:
            training.run_single_allocation(plan, ["--config", "recipe.yaml"])
        return run, archive, Path(directory.name)

    def test_exhausted_single_phase_advances_to_multi_in_same_allocation(self):
        single, multi = {"name": "single"}, {"name": "multi"}
        final = {"total_steps": 15, "checkpoint": "/saved/multi/step_15"}
        run, archive, directory = self.run_driver([
            (single, None), (multi, None), (multi, None), (None, final), (None, final),
        ])
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIn("--ifgym-phase-child", call.args[0])
            self.assertNotIn("sbatch", call.args[0])
        archive.assert_called_once()
        self.assertTrue((directory / "complete.json").is_file())

    def test_incomplete_single_phase_is_not_retried_and_multi_does_not_start(self):
        single = {"name": "single"}
        run, archive, directory = self.run_driver([(single, None)] * 3)
        self.assertEqual(run.call_count, 1)
        archive.assert_not_called()
        self.assertFalse((directory / "complete.json").exists())

    def test_failed_child_propagates_without_any_followup_submission(self):
        with self.assertRaises(subprocess.CalledProcessError):
            self.run_driver([({"name": "single"}, None)],
                            subprocess.CalledProcessError(1, ["python"]))


if __name__ == "__main__":
    unittest.main()
