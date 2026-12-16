#!/usr/bin/env python3
"""Standard IF expert entrypoint: retain curriculum compatibility, then run NeMo Gym GRPO."""
from __future__ import annotations

import os
import json
import runpy
import sys
from pathlib import Path

# W&B falls back to another directory if its run directory does not exist.
if os.environ.get('SITE') in ('alps', 'cscs'):
    scratch = Path('/iopsstor/scratch/cscs') / os.environ['USER']
    wandb_paths = [Path(os.environ[key]) for key in
                   ('WANDB_DIR', 'WANDB_DATA_DIR', 'WANDB_CACHE_DIR',
                    'WANDB_ARTIFACT_DIR', 'WANDB_CONFIG_DIR')]
    for path in [*wandb_paths, Path(os.environ['WANDB_DATA_DIR']) / 'artifacts' / 'staging']:
        if not path.resolve().is_relative_to(scratch):
            raise RuntimeError(f'W&B path must resolve under {scratch}: {path}')
        path.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, '/opt/nemo-rl')
from nemo_rl.algorithms import grpo
from nemo_rl.utils.config import load_config_with_inheritance
from runtime import install, install_validation_reward_metrics

if source_path := os.environ.get('IFGYM_RESUME_CHECKPOINT'):
    source = Path(source_path).resolve(strict=True)
    total_steps = json.loads((source / 'training_info.json').read_text())['total_steps']
    if source.name != f'step_{total_steps}':
        raise RuntimeError(f'Invalid continuation checkpoint: {source}')

    class ContinuationCheckpointManager(grpo.CheckpointManager):
        def get_latest_checkpoint_path(self):
            output = self.checkpoint_dir.resolve()
            if source.is_relative_to(output) or output.is_relative_to(source.parent):
                raise RuntimeError(f'Continuation output overlaps source checkpoints: {output}')
            checkpoint = super().get_latest_checkpoint_path()
            if checkpoint is None:
                print(f'Restoring continuation checkpoint {source}', flush=True)
                return str(source)
            return checkpoint

    grpo.CheckpointManager = ContinuationCheckpointManager

config_path = sys.argv[sys.argv.index('--config') + 1]
config = load_config_with_inheritance(config_path)
install(grpo, scheduler_from_config=bool(config.get('ifgym', {}).get('scheduler')))
install_validation_reward_metrics(grpo)
runpy.run_path('/opt/nemo-rl/examples/nemo_gym/run_grpo_nemo_gym.py', run_name='__main__')
