"""Compute per-turn C, Q and A from saved calibration answers and grades."""

import argparse
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from statistics import mean

from ifgym.instructions.instructions_registry import (
    INSTRUCTION_DICT,
    get_verifier_type,
    history_instruction_kwargs,
)
from resources_servers.ifgym.judge import homonym_score_components


def prepare_constraints(cases):
    turns, failures = {}, Counter()
    for case in cases:
        turn_id = case['id']
        if turn_id in turns:
            raise ValueError(f'Duplicate calibration turn {turn_id}')
        response = case['answer']
        previous = [message['content'] for message in case['history'] if message['role'] == 'assistant']
        if len(previous) != case['turn_idx'] - 1:
            raise ValueError(f'Incomplete assistant history for {turn_id}')
        constraints = case['active_constraints']
        semantic = {
            f"{turn_id}:{constraint['handle']}": constraint
            for constraint in constraints
            if get_verifier_type(constraint['constraint_id']) == 'llm_judge'
        }
        if 'deterministic_checks' in case:
            checks = case['deterministic_checks']
            if len(checks) + len(semantic) != len(constraints):
                raise ValueError(f'Incomplete deterministic checks for {turn_id}')
            errors = [check['error'] for check in checks if check['error']]
            failures.update(errors)
            passed = None if errors else sum(check['passed'] for check in checks)
            turns[turn_id] = (len(constraints), passed, semantic, response)
            continue
        checked, passed = 0, 0
        for constraint in constraints:
            cid = constraint['constraint_id']
            if get_verifier_type(cid) == 'llm_judge':
                continue
            try:
                checker = INSTRUCTION_DICT[cid](cid)
                kwargs = dict(constraint.get('kwargs') or {})
                runtime = history_instruction_kwargs(cid, previous[-1] if previous else None, previous)
                missing = set(checker.get_instruction_args_keys() or ()) - runtime.keys() - kwargs.keys()
                if missing:
                    raise ValueError(f'Missing checker arguments for {cid}: {sorted(missing)}')
                checker.build_description(**(kwargs | runtime))
                passed += bool(response and response.strip() and checker.check_following(response))
                checked += 1
            except Exception as error:
                failures[f'{cid}:{type(error).__name__}'] += 1
        deterministic = passed if checked + len(semantic) == len(constraints) else None
        turns[turn_id] = (len(constraints), deterministic, semantic, response)
    return turns, failures


def load_report(path, mode, expected, case_hash):
    report = json.loads(path.read_text())
    rows = {row['case_id']: row for row in report['rows']}
    if (report['mode'] != mode or report['cases_sha256'] != case_hash
            or len(rows) != len(report['rows']) or rows.keys() != expected
            or any(row['repeat'] != 1 for row in rows.values())):
        raise ValueError(f'{path} does not cover the frozen cases exactly once')
    return report, rows


def summarize(turns, semantic, quality, cutoff):
    constraint_scores = []
    for total, deterministic, targets, response in turns.values():
        outcomes = {target: semantic[target]['actual'] for target in targets} if response.strip() else {}
        if deterministic is None or any(outcome not in ('pass', 'fail') for outcome in outcomes.values()):
            continue
        credit = deterministic
        for target, outcome in outcomes.items():
            constraint = targets[target]
            if constraint['constraint_id'] == 'nonverifiable:homonym_two_senses':
                components = homonym_score_components(constraint.get('kwargs') or {}, response, outcome == 'pass')
                credit += sum(components.values())
            else:
                credit += outcome == 'pass'
        constraint_scores.append(credit / total if total else 0.0)

    quality_scores = [row['quality'] for row in quality.values() if row['quality'] is not None]
    return {
        'C': mean(constraint_scores) if constraint_scores else None,
        'Q': mean(quality_scores) if quality_scores else None,
        'A': mean(score >= cutoff for score in quality_scores) if quality_scores else None,
        'counts': {'C': len(constraint_scores), 'Q': len(quality_scores), 'A': len(quality_scores)},
        'calibration': {'turns': len(turns), 'adequacy_cutoff': cutoff},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--reports', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()

    quality_source = (args.cases / 'quality_cases.jsonl').read_bytes()
    semantic_source = (args.cases / 'semantic_cases.jsonl').read_bytes()
    quality_hash = sha256(quality_source).hexdigest()
    semantic_hash = sha256(semantic_source).hexdigest()
    turns, failures = prepare_constraints(json.loads(line) for line in quality_source.splitlines() if line.strip())
    targets = {target for _, _, ids, _ in turns.values() for target in ids}

    paths = sorted(args.reports.glob('*/quality.json'))
    if not paths:
        raise ValueError(f'No calibration reports in {args.reports}')
    args.out.mkdir(parents=True, exist_ok=True)
    for path in paths:
        quality_report, quality = load_report(path, 'quality', turns.keys(), quality_hash)
        _, semantic = load_report(path.with_name('semantic.json'), 'semantic', targets, semantic_hash)
        metrics = summarize(turns, semantic, quality, quality_report['adequacy_min_quality'])
        metrics['deterministic_failures'] = dict(failures)
        output = args.out / f'{path.parent.name}.json'
        with output.open('x') as stream:
            json.dump(metrics, stream, indent=2)
            stream.write('\n')
        print(f'{path.parent.name}: {metrics}')


if __name__ == '__main__':
    main()
