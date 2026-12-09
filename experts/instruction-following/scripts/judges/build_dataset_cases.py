#!/usr/bin/env python3
"""Sample validation episodes and collect candidate answers from a chat endpoint."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import urllib.request

from ifgym.instructions.deterministic_scoring import score_deterministic_turn
from ifgym.instructions.response_limits import resolve_response_limits


def semantic(turn):
    return [c for c in turn['active_constraints'] if c['constraint_id'].startswith('nonverifiable:')]


def select(episodes, count, max_turns, seed):
    rng = random.Random(seed)
    episodes = list(episodes)
    rng.shuffle(episodes)
    selected, covered, splits = [], set(), set()
    remaining = max_turns
    all_ids = {c['constraint_id'] for e in episodes for t in e['turns'] for c in semantic(t)}
    while episodes and len(selected) < count:
        candidates = [e for e in episodes if len(e['turns']) <= remaining - (count - len(selected) - 1)]
        if not candidates:
            break
        def score(e):
            ids = {c['constraint_id'] for t in e['turns'] for c in semantic(t)}
            v_only = any(not semantic(t) and t['active_constraints'] for t in e['turns'])
            return (len(ids - covered), e['split_type'] not in splits, v_only and 'v_only' not in splits, len(e['turns']))
        best = max(candidates, key=score)
        selected.append(best)
        episodes.remove(best)
        remaining -= len(best['turns'])
        splits.add(best['split_type'])
        if any(not semantic(t) and t['active_constraints'] for t in best['turns']):
            splits.add('v_only')
        covered.update(c['constraint_id'] for t in best['turns'] for c in semantic(t))
    if covered != all_ids or 'single' not in splits or not (splits - {'single', 'v_only'}) or 'v_only' not in splits:
        raise ValueError(f'Insufficient sample coverage: missing IDs {sorted(all_ids-covered)}, categories {sorted(splits)}; increase episode or turn limit')
    return selected


def generate(episode, args):
    history, quality_history, semantic_cases, quality_cases = [], [], [], []
    answers, counting_answers = [], []
    instructions = episode['metadata']['non_verifiable']['constraints_by_handle']
    task = ''
    for turn in episode['turns']:
        if turn.get('task_text'):
            task = turn['task_text']
        messages = history + [{'role': 'user', 'content': turn['rendered_prompt']}]
        body = json.dumps({'model': args.model, 'messages': messages, 'max_tokens': args.max_tokens, 'temperature': 0, 'stream': False}).encode()
        headers = {'Content-Type': 'application/json'}
        if os.environ.get('IFGYM_CANDIDATE_API_KEY'):
            headers['Authorization'] = 'Bearer ' + os.environ['IFGYM_CANDIDATE_API_KEY']
        request = urllib.request.Request(args.endpoint, data=body, headers=headers)
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            choice = json.load(response)['choices'][0]
        answer, finish = choice['message'].get('content'), choice['finish_reason']
        if not isinstance(answer, str) or finish not in {'stop', 'length'}:
            raise ValueError(f"Invalid completion ({finish}) for {episode['sample_id']} turn {turn['turn_idx']}")
        base = {
            'id': f"{episode['sample_id']}:turn-{turn['turn_idx']}",
            'turn_id': f"{episode['sample_id']}:turn-{turn['turn_idx']}",
            'episode_id': episode['sample_id'], 'split_type': episode['split_type'],
            'turn_idx': turn['turn_idx'], 'task': task, 'tags': ['dataset'],
            'rendered_prompt': turn['rendered_prompt'], 'answer': answer,
            'history': history, 'active_constraints': turn['active_constraints'],
            'candidate_finish_reason': finish,
        }
        previous = answers[-1] if answers else None
        previous_counting = counting_answers[-1] if counting_answers else None
        limits = resolve_response_limits(turn['active_constraints'], previous_counting)
        judged = semantic(turn)
        deterministic = [c for c in turn['active_constraints'] if c not in judged]
        counting_answer, grades = score_deterministic_turn(answer, deterministic, previous, answers, counting_answers)
        checks = [
            {'passed': grade.passed, 'error': type(grade.error).__name__ if grade.error else None}
            for grade in grades
        ]
        quality_cases.append(base | {
            'quality_history': quality_history, 'response_limits': limits, 'deterministic_checks': checks,
        })
        for constraint in judged:
            handle = constraint['handle']
            case = base | {
                'id': base['id'] + ':' + handle, 'constraint_id': constraint['constraint_id'],
                'constraint_handle': handle, 'kwargs': constraint['kwargs'],
                'instruction_as_shown': instructions[handle]['instruction_as_shown'],
            }
            semantic_cases.append(case)
        history = messages + [{'role': 'assistant', 'content': answer}]
        quality_history = quality_history + [
            {'role': 'user', 'content': turn.get('task_text') or ''},
            {'role': 'assistant', 'content': answer},
        ]
        answers.append(answer)
        counting_answers.append(counting_answer)
    return semantic_cases, quality_cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, action='append', help='Wrapped or raw episode JSONL; repeat for multiple sources')
    p.add_argument('--turns', type=int, help='Select exactly this many distinct turns')
    p.add_argument('--repeat-turns', type=int, default=0, help='Record a deterministic subset of selected turns for repeats')
    p.add_argument('--endpoint', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--episodes', type=int, default=16)
    p.add_argument('--max-turns', type=int, default=72)
    p.add_argument('--concurrency', type=int, default=8)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max-tokens', type=int, default=1024)
    p.add_argument('--timeout', type=int, default=300)
    args = p.parse_args()
    if min(args.episodes, args.max_turns, args.concurrency, args.max_tokens, args.timeout) < 1:
        p.error('numeric limits must be positive')
    if args.turns is not None and (args.turns < 1 or not 0 <= args.repeat_turns <= args.turns):
        p.error('turns must be positive and repeat-turns between zero and turns')
    if args.turns is None and args.repeat_turns:
        p.error('--repeat-turns requires --turns')
    episodes = []
    for path in args.dataset:
        with open(path) as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    episode = row.get('episode', row)
                    episodes.append(episode)
    if len({e['sample_id'] for e in episodes}) != len(episodes):
        raise ValueError('Duplicate episode IDs in dataset sources')
    selected_ids, repeat_ids = None, []
    if args.turns is None:
        selected = select(episodes, args.episodes, args.max_turns, args.seed)
    else:
        turns = [(e, t) for e in episodes for t in e['turns']]
        if args.turns > len(turns):
            raise ValueError(f'Requested {args.turns} turns, only {len(turns)} available')
        rng = random.Random(args.seed)
        rng.shuffle(turns)
        all_ids = {c['constraint_id'] for _, t in turns for c in semantic(t)}
        chosen, covered = [], set()
        while covered != all_ids:
            best = max(turns, key=lambda item: len({c['constraint_id'] for c in semantic(item[1])} - covered))
            chosen.append(best)
            turns.remove(best)
            covered.update(c['constraint_id'] for c in semantic(best[1]))
        if len(chosen) > args.turns:
            raise ValueError('Requested turn count is too small for semantic constraint coverage')
        chosen.extend(turns[:args.turns - len(chosen)])
        selected_ids = {f"{e['sample_id']}:turn-{t['turn_idx']}" for e, t in chosen}
        if len(selected_ids) != args.turns:
            raise ValueError('Duplicate turn IDs in dataset sources')
        repeat_ids = rng.sample(sorted(selected_ids), args.repeat_turns)
        selected = []
        for e in episodes:
            indices = [i for i, t in enumerate(e['turns']) if f"{e['sample_id']}:turn-{t['turn_idx']}" in selected_ids]
            if indices:
                selected.append(e | {'turns': e['turns'][:max(indices) + 1]})
    print(f"Selected {len(selected)} episodes, {sum(len(e['turns']) for e in selected)} turns", flush=True)
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda e: generate(e, args), selected))
    sem = [c for s, _ in results for c in s]
    quality = [c for _, q in results for c in q]
    if selected_ids is not None:
        sem = [c for c in sem if c['turn_id'] in selected_ids]
        quality = [c for c in quality if c['turn_id'] in selected_ids]
        assert len(quality) == args.turns
    coverage = {'episodes': len(selected), 'turns': len(quality), 'semantic_cases': len(sem), 'constraints': dict(sorted(Counter(c['constraint_id'] for c in sem).items())), 'episode_splits': dict(Counter(e['split_type'] for e in selected)), 'v_only_turns': sum(bool(q['active_constraints']) and not any(c['constraint_id'].startswith('nonverifiable:') for c in q['active_constraints']) for q in quality), 'episode_ids': [e['sample_id'] for e in selected], 'seed': args.seed}
    if selected_ids is not None:
        coverage.update({'sources': args.dataset, 'selected_turn_ids': sorted(selected_ids), 'repeat_turn_ids': repeat_ids})
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for filename, cases in [('semantic_cases.jsonl', sem), ('quality_cases.jsonl', quality)]:
        with (out / filename).open('x') as f:
            for case in cases:
                f.write(json.dumps(case, ensure_ascii=False) + '\n')
    with (out / 'coverage.json').open('x') as f:
        json.dump(coverage, f, indent=2)
        f.write('\n')
    print(json.dumps(coverage, indent=2))


if __name__ == '__main__':
    main()
