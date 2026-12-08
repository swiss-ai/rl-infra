#!/usr/bin/env python3
"""Wrap generated IF episodes for NemoGymDataset; run data preparation in an allocation."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--generated-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(
        'ifgym_data', root / 'Gym/resources_servers/ifgym/prepare_nemogym_dataset.py')
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    outputs = adapter.prepare_generated_root(args.generated_root, args.output_root)
    for (phase, split), (path, rows) in outputs.items():
        print(f'{phase}/{split}: {rows} wrapped rows at {path}')


if __name__ == '__main__':
    main()
