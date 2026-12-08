#!/usr/bin/env python3
"""Wrap generated IF episodes for NemoGymDataset; run data preparation in an allocation."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import tempfile
from contextlib import ExitStack
from typing import Sequence
from collections import Counter
from pathlib import Path


def merge_interleaved_jsonl(inputs: Sequence[Path], output_path: Path) -> int:
    """Round-robin every wrapped JSONL stream and publish the complete result atomically."""
    import itertools

    if not inputs:
        raise ValueError("at least one input stream is required")
    resolved_inputs = {path.resolve() for path in inputs}
    if output_path.resolve() in resolved_inputs:
        raise ValueError(f"output path overlaps a source file: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    count = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as output:
            temporary_path = Path(output.name)
            with ExitStack() as stack:
                streams = [stack.enter_context(path.open(encoding="utf-8")) for path in inputs]
                for pair in itertools.zip_longest(*streams):
                    for line in pair:
                        if line is not None:
                            if not line.strip():
                                raise ValueError(f"blank line in wrapped input for {output_path}")
                            output.write(line if line.endswith("\n") else line + "\n")
                            count += 1
            if not count:
                raise ValueError(f"no rows found for {output_path}")
        os.replace(temporary_path, output_path)
    except BaseException:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--all-conversations', action='store_true',
                        help='Round-robin single/random/correlated episodes for both turn regimes in each batch')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(
        'ifgym_data', root / 'Gym/resources_servers/ifgym/prepare_nemogym_dataset.py')
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    outputs = adapter.prepare_generated_root(args.generated_root, args.output_root)
    for (phase, split), (path, rows) in outputs.items():
        print(f'{phase}/{split}: {rows} wrapped rows at {path}')
    if args.all_conversations:
        destination = args.output_root / 'all-conversations'
        destination.mkdir(parents=True, exist_ok=True)
        summary = {}
        for split, filename in [('train', 'train.jsonl'), ('val', 'validation.jsonl')]:
            sources = [outputs[(phase, split)][0] for phase in ('single', 'random', 'correlated')]
            target = destination / filename
            rows = merge_interleaved_jsonl(sources, target)
            counts, first_batch, first_three = Counter(), Counter(), Counter()
            with target.open() as handle:
                for index, line in enumerate(handle):
                    row = json.loads(line)
                    category = 'single_turn' if row['episode']['n_turns'] == 1 else 'multi_turn'
                    counts[category] += 1
                    if index < 128:
                        first_batch[category] += 1
                    if index < 384:
                        first_three[category] += 1
            assert sum(counts.values()) == rows
            assert first_batch['single_turn'] and first_batch['multi_turn']
            summary[split] = {'rows': rows, **counts, 'first_128': dict(first_batch),
                              'first_384': dict(first_three), 'path': str(target)}
        (destination / 'manifest.json').write_text(json.dumps(summary, indent=2) + '\n')
        print(json.dumps({'all_conversations': summary}, indent=2))



if __name__ == '__main__':
    main()
