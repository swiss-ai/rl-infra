#!/usr/bin/env python3
"""Stage validated pinned loading code and linked Chonk shards using the workspace's existing helper."""
import argparse
import importlib.util
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--destination', type=Path, required=True)
args = parser.parse_args()
root = Path(__file__).resolve().parents[5]
spec = importlib.util.spec_from_file_location('ifgym_chonk_stage', root / 'scripts/prepare_chonk_export.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(module.stage(args.source, args.destination, Path(__file__).with_name('hfconverter-c2ab4910948b')))
