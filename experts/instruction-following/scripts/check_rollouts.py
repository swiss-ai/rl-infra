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
    reason = info.get('truncation_reason') or (row['response'].get('incomplete_details') or {}).get('reason')
    masked = bool((row.get('instance_config') or {}).get('mask_sample') or row.get('mask_sample')
                  or info.get('mask_sample'))
    grade_failure = info.get('grade_failure') if reason == 'unresolved_grade' else None
    if reason == 'unresolved_grade' and (
        not masked or not row.get('truncated') or not grade_failure
        or grade_failure.get('turn_idx') != len(rewards) + 1
    ):
        raise ValueError(f"unresolved grade lacks its failure status or mask for {info['sample_id']}")
    messages = 0
    assistant_block = False
    for item in row['response']['output']:
        if item.get('role') in {'user', 'tool'}:
            assistant_block = False
        elif item.get('role') == 'assistant' or item.get('type') == 'reasoning':
            if not assistant_block:
                messages += 1
            assistant_block = True
    extra_messages = (0, 1) if grade_failure else (0,)
    if messages - len(rewards) not in extra_messages or len(info['turn_details']) != len(rewards):
        raise ValueError(f"turn rewards/messages are misaligned for {info['sample_id']}")
    turns = expected_turns[info['sample_id']]
    if len(rewards) > turns:
        raise ValueError('rollout has more graded turns than its source episode')
    return {'regime': 'single_turn' if turns == 1 else 'multi_turn', 'turns': len(rewards),
            'requested_turns': turns, 'failure': bool(row.get('failure_reason') or grade_failure),
            'grade_failure': grade_failure['code'] if grade_failure else None,
            'reward': sum(rewards) / len(rewards) if rewards and not masked else None,
            'masked': masked,
            'context_exhausted': bool(row.get('context_exhausted')),
            'truncated': bool(row.get('truncated')), 'max_output_tokens': reason == 'max_output_tokens'}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--rollout-dir', type=Path, required=True)
    parser.add_argument('--split', choices=('train', 'validation'), default='train')
    parser.add_argument('--require-both', action='store_true')
    args = parser.parse_args()
    expected = {}
    with args.dataset.open() as handle:
        for line in handle:
            episode = json.loads(line)['episode']
            expected[episode['sample_id']] = episode['n_turns']
    results = {}
    pattern = 'train_weights*.jsonl' if args.split == 'train' else 'validation_step*.jsonl'
    for path in sorted(args.rollout_dir.glob(pattern)):
        counts, requested, graded, grade_failures = Counter(), Counter(), Counter(), Counter()
        total_reward = 0.0
        with path.open() as handle:
            for line in handle:
                item = inspect_rollout(json.loads(line), expected)
                counts[item['regime']] += 1
                counts['graded_turns'] += item['turns']
                counts['failures'] += item['failure']
                counts['masked'] += item['masked']
                if item['grade_failure']:
                    grade_failures[item['grade_failure']] += 1
                if item['reward'] is not None:
                    total_reward += item['reward']
                    counts['rewarded_trajectories'] += 1
                counts['context_exhausted'] += item['context_exhausted']
                counts['actually_multi_turn'] += item['turns'] >= 2
                counts['fully_graded_requested_turns'] += item['turns'] == item['requested_turns']
                counts['truncated'] += item['truncated']
                counts['max_output_tokens'] += item['max_output_tokens']
                requested[item['requested_turns']] += 1
                graded[item['turns']] += 1
        if args.require_both and not (counts['single_turn'] and counts['multi_turn']):
            raise ValueError(f'both conversation lengths were not exercised in {path}')
        rated = counts['rewarded_trajectories']
        results[path.name] = {**counts, 'valid_trajectory_reward_mean': total_reward / rated if rated else None,
                              'grade_failure_counts': dict(grade_failures),
                              'requested_turn_histogram': dict(sorted(requested.items())),
                              'graded_turn_histogram': dict(sorted(graded.items()))}
    if not results:
        raise ValueError(f'no saved {args.split} rollouts found')
    print(json.dumps({'turn_message_alignment': 'passed', 'batches': results}, indent=2))


if __name__ == '__main__':
    main()
