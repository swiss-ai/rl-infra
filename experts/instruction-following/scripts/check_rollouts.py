#!/usr/bin/env python3
"""Check saved Gym rollout turn/message alignment against the selected wrapped dataset."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path


def inspect_rollout(row: dict, expected_turns: dict[str, int]) -> dict:
    info = row['info']
    rewards = info['turn_rewards']
    messages = sum(item.get('role') == 'assistant' for item in row['response']['output'])
    if len(rewards) != messages or len(info['turn_details']) != len(rewards):
        raise ValueError(f"turn rewards/messages are misaligned for {info['sample_id']}")
    turns = expected_turns[info['sample_id']]
    if len(rewards) > turns:
        raise ValueError('rollout has more graded turns than its source episode')
    return {'regime': 'single_turn' if turns == 1 else 'multi_turn', 'turns': len(rewards),
            'failure': bool(row.get('failure_reason')), 'context_exhausted': bool(row.get('context_exhausted'))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--rollout-dir', type=Path, required=True)
    parser.add_argument('--require-both', action='store_true')
    args = parser.parse_args()
    expected = {}
    with args.dataset.open() as handle:
        for line in handle:
            episode = json.loads(line)['episode']
            expected[episode['sample_id']] = episode['n_turns']
    results = {}
    for path in sorted(args.rollout_dir.glob('train_weights*.jsonl')):
        counts = Counter()
        with path.open() as handle:
            for line in handle:
                item = inspect_rollout(json.loads(line), expected)
                counts[item['regime']] += 1
                counts['graded_turns'] += item['turns']
                counts['failures'] += item['failure']
                counts['context_exhausted'] += item['context_exhausted']
        if args.require_both and not (counts['single_turn'] and counts['multi_turn']):
            raise ValueError(f'both conversation lengths were not exercised in {path}')
        results[path.name] = dict(counts)
    if not results:
        raise ValueError('no saved training rollouts found')
    print(json.dumps({'turn_message_alignment': 'passed', 'batches': results}, indent=2))


if __name__ == '__main__':
    main()
