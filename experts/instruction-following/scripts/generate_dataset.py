#!/usr/bin/env python3
"""Regenerate IF-Gym RL data via the parent checkout's Slurm frontend.

Run: python3.11 experts/instruction-following/scripts/generate_dataset.py
     --inputs-root PATH --train-total 3000 [parent frontend options]
The frontend defaults to a dry run; pass --submit to submit one job.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def scratch_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    roots = (Path('/iopsstor/scratch/cscs'), Path('/capstor/scratch/cscs'))
    if not any(resolved.is_relative_to(root) and resolved != root for root in roots):
        raise ValueError(f'{label} must be under /iopsstor/scratch/cscs or /capstor/scratch/cscs')
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs-root', type=Path, required=True,
                        help='directory containing source-datasets/ and related-chains/chains.jsonl')
    parser.add_argument('--ifgym-root', type=Path, help='parent if-gym checkout; defaults to IFGYM_ROOT or nested checkout')
    parser.add_argument('--work-root', type=Path, help='scratch data root for new configs and datasets')
    parser.add_argument('--output-dir', type=Path, help='explicit scratch dataset output directory')
    parser.add_argument('--config-output-dir', type=Path, help='explicit scratch config snapshot directory')
    parser.add_argument('--python-bin', type=Path, help='Python used by the Slurm job')
    parser.add_argument('--overrides', type=Path, help='parent YAML overrides')
    parser.add_argument('--override', action='append', default=[], metavar='PATH=VALUE')
    args, forwarded = parser.parse_known_args()
    try:
        blocked = ('--data-root', '--config-source-dir')
        if any(item.startswith('--') and any(option.startswith(item.split('=', 1)[0]) for option in blocked) for item in forwarded):
            raise ValueError('use --work-root and the parent checkout configs; --data-root and --config-source-dir are not accepted')
        nested_root = Path(__file__).resolve().parents[4]
        root = Path(args.ifgym_root or os.environ.get('IFGYM_ROOT') or nested_root).expanduser().resolve()
        frontend = root / 'scripts/generate_rl_dataset_job.py'
        if not frontend.is_file() or not (root / 'configs/datasets/rl/base/single.yaml').is_file():
            raise ValueError('set --ifgym-root or IFGYM_ROOT to the parent if-gym checkout')
        inputs = args.inputs_root.expanduser().resolve()
        seeds = inputs / 'source-datasets'
        chains = inputs / 'related-chains/chains.jsonl'
        files = sorted(seeds.glob('*/eligible_seed_tasks.jsonl'))
        if not files or not chains.is_file() or not all(p.is_file() and os.access(p, os.R_OK) for p in [*files, chains]):
            raise ValueError('inputs root must contain readable source-datasets/*/eligible_seed_tasks.jsonl and related-chains/chains.jsonl')
        work = scratch_path(args.work_root or Path('/iopsstor/scratch/cscs') / os.environ['USER'] / 'datasets/ifgym', '--work-root')
        protected = {'seed_pool_path', 'chain_pool_path'}
        for item in args.override:
            key = item.partition('=')[0].split('.')[-1]
            if key in protected:
                raise ValueError('set source paths only through --inputs-root')
        python = os.environ.get('IFGYM_PYTHON') or sys.executable
        if args.overrides:
            loaded = subprocess.run(
                [python, '-c', 'import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding="utf-8")) or {}))', str(args.overrides)],
                check=True, capture_output=True, text=True)
            settings = json.loads(loaded.stdout)
            if not isinstance(settings, dict):
                raise ValueError('--overrides must contain a YAML mapping')
            if protected.intersection(settings) or any(isinstance(settings.get(k), dict) and protected.intersection(settings[k]) for k in ('single', 'random', 'correlated')):
                raise ValueError('set source paths only through --inputs-root')
        command = [python, str(frontend), '--data-root', str(work),
                   '--python-bin', str(args.python_bin or python)]
        for option, value in (('--output-dir', args.output_dir), ('--config-output-dir', args.config_output_dir)):
            if value is not None:
                command += [option, str(scratch_path(value, option))]
        if args.overrides:
            command += ['--overrides', str(args.overrides)]
        for item in args.override:
            command += ['--override', item]
        command += ['--override', 'seed_pool_path=' + json.dumps(str(seeds)),
                    '--override', 'chain_pool_path=' + json.dumps(str(chains)), *forwarded]
        return subprocess.run(command, cwd=root, check=False).returncode
    except (KeyError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
