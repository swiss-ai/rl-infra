#!/usr/bin/env python3
"""Standard IF expert entrypoint: retain curriculum compatibility, then run NeMo Gym GRPO."""
from __future__ import annotations

import runpy
import sys

sys.path.insert(0, '/opt/nemo-rl')
from nemo_rl.algorithms import grpo
from nemo_rl.utils.config import load_config_with_inheritance
from runtime import install

config_path = sys.argv[sys.argv.index('--config') + 1]
config = load_config_with_inheritance(config_path)
install(grpo, scheduler_from_config=bool(config.get('ifgym', {}).get('scheduler')))
runpy.run_path('/opt/nemo-rl/examples/nemo_gym/run_grpo_nemo_gym.py', run_name='__main__')
