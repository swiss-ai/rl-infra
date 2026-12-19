#!/usr/bin/env python3
"""Archived KISTI runtime selector; delegates shared source checks to scripts/setup/runtime_verifier.py."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

EXPERT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(EXPERT / 'scripts/setup'))
import runtime_verifier as core

pin_values = core.pin_values
runtime_paths = core.runtime_paths
expected_stack = core.expected_stack
gym_patch_stamp = core.gym_patch_stamp
_env = core._env


def _owned_roots() -> tuple[Path, Path]:
    user = os.environ.get('USER') or os.environ.get('LOGNAME')
    if not user or user in {'.', '..'} or '/' in user:
        raise ValueError("cannot determine the current user's HANGANG paths")
    return Path('/home01') / user, Path('/scratch') / user


def validate_ownership(checkout: Path, projects: Path, scratch: Path, repo: Path) -> None:
    core.validate_ownership(checkout, projects, scratch, repo, roots=_owned_roots())


def verify(checkout: Path, projects: Path, scratch: Path, repo: Path) -> dict:
    return core.verify(checkout, projects, scratch, repo, roots=_owned_roots())

def select(args: argparse.Namespace) -> dict:
    preferred = Path(args.preferred).resolve()
    fallback = Path(args.fallback).resolve()
    projects, scratch = Path(args.projects).resolve(), Path(args.scratch).resolve()
    repo = Path(args.repo).resolve()
    validate_ownership(preferred, projects, scratch, repo)
    validate_ownership(fallback, projects, scratch, repo)
    # Existing preferred paths are authoritative; never silently mask a stale or partial checkout.
    if preferred.exists() or preferred.is_symlink():
        return verify(preferred, projects, scratch, repo)
    if not args.explicit and (fallback.exists() or fallback.is_symlink()):
        return verify(fallback, projects, scratch, repo)
    desired = preferred if args.explicit else projects / "ifgym-nemo-rl-runtime/nemo-rl"
    return {
        "status": "missing",
        "env": _env(runtime_paths(desired, projects, scratch), projects),
        "prepare": {"checkout": str(desired), "projects": str(projects), "scratch": str(scratch)},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    select_parser = commands.add_parser("select")
    select_parser.add_argument("--preferred", required=True)
    select_parser.add_argument("--fallback", required=True)
    select_parser.add_argument("--projects", required=True)
    select_parser.add_argument("--scratch", required=True)
    select_parser.add_argument("--repo", required=True)
    select_parser.add_argument("--explicit", action="store_true")
    verify_parser = commands.add_parser("verify")
    verify_parser.add_argument("--checkout", required=True)
    verify_parser.add_argument("--projects", required=True)
    verify_parser.add_argument("--scratch", required=True)
    verify_parser.add_argument("--repo", required=True)
    args = parser.parse_args()
    try:
        result = select(args) if args.command == "select" else verify(
            Path(args.checkout), Path(args.projects), Path(args.scratch), Path(args.repo)
        )
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
