#!/usr/bin/env python3
"""Compare all IF training leaves with the captured pre-restructure launch configs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

INFRA = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(INFRA / 'experts/instruction-following/scripts/runtime'))
from workflow import MODELS, HERE, _load_config_tree, effective_config


def normalize(config: dict) -> dict:
    result = json.loads(json.dumps(config))
    for key in ('recipe', 'size', 'context', 'job_time', 'script', 'pydeps', 'nodes', 'context_parallel'):
        result.pop(key, None)
    if 'sft_export' in result:
        export = result.pop('sft_export')
        assert export == '/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/posttraining/chonk-lc-131k-v0.3-iter_0017903', export
    result.setdefault('env', {}).setdefault('should_log_nemo_gym_responses', False)
    result['data']['train']['data_path'] = '<phase-train>'
    result['data']['validation']['data_path'] = '<phase-validation>'
    model = result['policy']['model_name']
    prefix = '${oc.env:IFGYM_MODEL_PATH,'
    if model.startswith(prefix):
        result['policy']['model_name'] = model[len(prefix):-1]
    generation = result['policy']['generation']
    if generation.get('system_prompt_file'):
        generation['system_prompt_file'] = generation['system_prompt_file'].replace('/envs/', '/shared/frames/')
    return result


def leaves(value: object, path: str = '') -> dict:
    if not isinstance(value, dict):
        return {path: value}
    return {key: leaf for name, child in value.items()
            for key, leaf in leaves(child, f'{path}.{name}' if path else name).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, required=True)
    parser.add_argument('--frozen', nargs=2, action='append', metavar=('MODEL', 'CONFIG'),
                        help='Also check an actual launch-frozen config.yaml')
    args = parser.parse_args()
    checks = [(model, effective_config(HERE / filename, args.checkout), 'expert task')
              for model, filename in MODELS.items()]
    variant = INFRA / 'experts/instruction-following/dev/chonk-v3.yaml'
    checks.append(('chonk-12n', effective_config(variant, args.checkout), 'Chonk v3, model export only'))
    checks.extend((model, _load_config_tree(Path(filename), args.checkout), filename)
                  for model, filename in args.frozen or [])
    for model, config, source in checks:
        baseline = json.loads((Path(__file__).resolve().parent.parent / 'archive/equivalence' / f'{model}-launch.json').read_text())
        expected, actual = leaves(normalize(baseline)), leaves(normalize(config))
        differences = {key: {'before': expected.get(key), 'after': actual.get(key)}
                       for key in expected.keys() | actual.keys()
                       if expected.get(key) != actual.get(key)}
        if differences:
            raise SystemExit(f'{model}: {source}\n{json.dumps(differences, indent=2, sort_keys=True)}')
        print(f'{model}: {len(actual)} training leaves unchanged ({source})')


if __name__ == '__main__':
    main()
