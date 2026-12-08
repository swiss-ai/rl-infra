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






class SingleAllocationTests(unittest.TestCase):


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
            plan = {'site': 'hangang', 'model': 'chonk-v3', 'nodes': 12, 'gpus_per_node': 4,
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
        plan = {'site': 'hangang', 'model': 'chonk-v3', 'nodes': 12, 'gpus_per_node': 0,
                'reusable_gym_environment': True}
        with self.assertRaisesRegex(ValueError, 'GPU allocation'):
            training.prepare_reusable_environment_overrides(plan, '/config.yaml', Path('/unused'), '12345')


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





if __name__ == "__main__":
    unittest.main()
