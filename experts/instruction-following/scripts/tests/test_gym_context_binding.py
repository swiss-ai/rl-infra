"""Check the expert's policy-to-Gym context binding against a prepared NeMo runtime.

Run with NEMO_RL_DIR pointing to that checkout and its OmegaConf/Hydra packages available.
"""
from __future__ import annotations

import ast
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


EXPERT = Path(__file__).resolve().parents[2]
INFRA = EXPERT.parents[1]


class GymContextBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nemo = Path(os.environ.get('NEMO_RL_DIR', '/opt/nemo-rl'))
        loader = cls.nemo / 'nemo_rl/utils/config.py'
        if not loader.is_file():
            raise unittest.SkipTest('NEMO_RL_DIR must point to a prepared NeMo runtime')
        try:
            from omegaconf import OmegaConf
            spec = importlib.util.spec_from_file_location('context_config_loader', loader)
            cls.config = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(cls.config)
        except ImportError as error:
            raise unittest.SkipTest(f'Prepared runtime config dependencies required: {error}')
        cls.omega = OmegaConf
        cls.config.register_omegaconf_resolvers()
        source = cls.nemo / 'nemo_rl/environments/nemo_gym.py'
        tree = ast.parse(source.read_text())
        function = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == '_build_gym_actor_config')
        namespace = dict(NemoGymConfig=dict, SHARDING_CONFIG_KEYS=(),
                         get_nemo_gym_uv_cache_dir=lambda: None,
                         get_nemo_gym_venv_dir=lambda: None)
        future = ast.ImportFrom(module='__future__', names=[ast.alias(name='annotations')], level=0)
        module = ast.fix_missing_locations(ast.Module(body=[future, function], type_ignores=[]))
        exec(compile(module, str(source), 'exec'), namespace)
        cls.actor_config = staticmethod(namespace['_build_gym_actor_config'])

    def check_limit(self, task, overrides, expected, generation_limit):
        environment = dict(RL_DATA_DIR='/tmp/datasets', RL_INFRA_DIR=str(INFRA),
                           IFGYM_MAX_TOTAL_SEQUENCE_LENGTH='12345')
        with patch.dict(os.environ, environment):
            config = self.config.load_config_with_inheritance(EXPERT / 'dev' / task)
            config = self.config.parse_hydra_overrides(config, overrides)
            resolved = self.omega.to_container(config, resolve=True)
            actor = self.actor_config(resolved['env']['nemo_gym'], base_urls=['http://unused'],
                                      model_name='unused', enable_router_replay=False,
                                      use_fastokens=False)
            gym_defaults = self.omega.load(self.nemo / '3rdparty/Gym-workspace/Gym/'
                                            'resources_servers/ifgym/configs/ifgym.yaml')
            # Gym's parser merges initial_global_config_dict after config_paths defaults.
            gym = self.omega.merge(gym_defaults, actor['initial_global_config_dict'])
            limit = gym.ifgym_resources_server.resources_servers.ifgym.max_total_sequence_length
            self.assertEqual(limit, expected)
            self.assertIsInstance(limit, int)
            self.assertEqual(resolved['policy']['max_total_sequence_length'], expected)
            self.assertEqual(resolved['policy']['generation']['vllm_cfg']['max_model_len'], expected)
            self.assertEqual(resolved['policy']['generation']['max_new_tokens'], generation_limit)

    def test_chonk_131k_overrides_ambient_edf_limit(self):
        self.check_limit('chonk-v3-14n.yaml', [], 131072, 8192)

    def test_final_cli_policy_override_reaches_gym(self):
        self.check_limit('chonk-v3-14n.yaml', ['policy.max_total_sequence_length=65536'],
                         65536, 8192)

    def test_apertus_8b_retains_32k_limit(self):
        self.check_limit('apertus8b-debug.yaml', [], 32768, 2048)
