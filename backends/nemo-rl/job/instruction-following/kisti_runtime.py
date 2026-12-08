#!/usr/bin/env python3
"""Read-only selector and verifier for the shared HANGANG IFGym source runtime."""

from __future__ import annotations

import argparse
import os
import hashlib
import json
import re
import shlex
import subprocess
import sys
from pathlib import Path


def pin_values(pin: Path) -> dict[str, str]:
    needed = {
        "NEMO_RL_COMMIT", "AUTOMODEL_COMMIT", "MEGATRON_COMMIT", "BRIDGE_COMMIT",
        "GYM_COMMIT", "VLLM_RUNNER_BLOB", "VLLM_APERTUS2_BLOB", "APERTUS_COMMON_COMMIT",
    }
    values: dict[str, str] = {}
    for line in pin.read_text().splitlines():
        match = re.match(r"^([A-Z][A-Z0-9_]*)=(.*)$", line.strip())
        if match and match.group(1) in needed:
            try:
                words = shlex.split(match.group(2), comments=True)
            except ValueError:
                continue
            if len(words) == 1 and words[0]:
                values[match.group(1)] = words[0]
    return values


def _owned_roots() -> tuple[Path, Path]:
    user = os.environ.get("USER") or os.environ.get("LOGNAME")
    if not user or user in {".", ".."} or "/" in user:
        raise ValueError("cannot determine the current user's HANGANG paths")
    return Path("/home01") / user, Path("/scratch") / user


def _inside(path: Path, roots: tuple[Path, ...]) -> bool:
    resolved = path.resolve()
    for root in roots:
        try:
            resolved.relative_to(root.resolve())
            return True
        except ValueError:
            pass
    return False


def validate_ownership(checkout: Path, projects: Path, scratch: Path, repo: Path) -> None:
    home_root, scratch_root = _owned_roots()
    if not _inside(scratch, (scratch_root,)):
        raise ValueError(f"scratch path must be inside {scratch_root}")
    if not _inside(projects, (home_root, scratch_root)):
        raise ValueError(f"projects path must be inside {home_root} or {scratch_root}")
    if not _inside(checkout, (projects, scratch_root)):
        raise ValueError("checkout path must be inside the selected projects or scratch directory")
    if not _inside(repo, (home_root,)):
        raise ValueError(f"source repository must be inside {home_root}")


def git_head(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    try:
        return subprocess.check_output(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL, text=True, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def blob(path: Path) -> str | None:
    if not path.is_file():
        return None
    try:
        return subprocess.check_output(
            ["git", "hash-object", str(path)], stderr=subprocess.DEVNULL,
            text=True, timeout=10,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def expected_stack(repo: Path) -> str:
    root = repo / "rl-infra/backends/nemo-rl"
    files = [root / "env/pin"]
    files += sorted((root / "patches/ray-sub").glob("*.patch"))
    files += sorted((root / "patches/nemo-rl").glob("*.patch"))
    digest = hashlib.sha256()
    for path in files:
        if path.is_file():
            digest.update(path.read_bytes())
    return digest.hexdigest()


def gym_patch_stamp(repo: Path) -> str:
    files = sorted((repo / "rl-infra/backends/nemo-rl/patches/gym").glob("*.patch"))
    data = b"".join(p.read_bytes() for p in files if p.is_file())
    # git hash-object --stdin is SHA-1 of the Git blob header plus bytes.
    return hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()


def reverse_patch_check(checkout: Path, patch_dir: Path, *, use_ledger: bool = False) -> bool:
    patches = sorted(patch_dir.glob("*.patch"))
    if not patches:
        return True
    recorded: set[str] = set()
    if use_ledger:
        try:
            git_dir = subprocess.check_output(
                ["git", "-C", str(checkout), "rev-parse", "--absolute-git-dir"],
                stderr=subprocess.DEVNULL, text=True, timeout=10,
            ).strip()
            recorded = set((Path(git_dir) / "rl-infra-applied").read_text().splitlines())
        except (OSError, subprocess.SubprocessError):
            pass
    for patch in patches:
        # Later Megatron patches replace earlier hunks; setup records each applied patch hash.
        if use_ledger and blob(patch) in recorded:
            continue
        try:
            subprocess.run(
                ["git", "-C", str(checkout), "apply", "--reverse", "--check", str(patch)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            return False
    return True


def added_patch_lines_present(patch: Path, target: Path) -> bool:
    try:
        content = target.read_text(errors="replace")
        additions = [line[1:] for line in patch.read_text().splitlines()
                     if line.startswith("+") and not line.startswith("+++")]
        return bool(additions) and all(line in content for line in additions)
    except OSError:
        return False


def runtime_paths(checkout: Path, projects: Path, scratch: Path) -> dict[str, Path]:
    return {
        "checkout": checkout,
        "automodel": checkout / "3rdparty/Automodel-workspace/Automodel",
        "megatron": projects / "megatron-lm-moe-apertus2",
        "bridge": projects / "megatron-bridge-apertus2",
        "gym": checkout / "3rdparty/Gym-workspace/Gym",
        "vllm_runner": Path(str(checkout) + "-vllm/gpu_model_runner.py"),
        "vllm_apertus2": Path(str(checkout) + "-vllm/apertus2.py"),
        "scratch": scratch,
    }


def verify(checkout: Path, projects: Path, scratch: Path, repo: Path) -> dict:
    checkout, projects, scratch, repo = map(Path.resolve, (checkout, projects, scratch, repo))
    validate_ownership(checkout, projects, scratch, repo)
    pin_file = repo / "rl-infra/backends/nemo-rl/env/pin"
    pins = pin_values(pin_file)
    required = ("NEMO_RL_COMMIT", "AUTOMODEL_COMMIT", "MEGATRON_COMMIT", "BRIDGE_COMMIT",
                "GYM_COMMIT", "VLLM_RUNNER_BLOB", "VLLM_APERTUS2_BLOB", "APERTUS_COMMON_COMMIT")
    missing = [key for key in required if not pins.get(key)]
    if missing:
        raise ValueError("pin file is missing required values: " + ", ".join(missing))
    paths = runtime_paths(checkout, projects, scratch)
    errors: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            errors.append(message)

    require(git_head(checkout) == pins.get("NEMO_RL_COMMIT"), "NeMo-RL checkout HEAD does not match pin")
    marker = checkout / ".ifgym-patch-stack"
    try:
        marker_value = marker.read_text().strip()
    except OSError:
        marker_value = ""
    require(marker_value == expected_stack(repo), "NeMo-RL patch-stack marker is missing or stale")
    require("class IFGymPerTurnGRPOAdvantageEstimator" in _read(checkout / "nemo_rl/algorithms/ifgym_grpo_adapter.py"), "IFGym NeMo-RL adapter is missing")
    require("RAY_SINGLE_SRUN" in _read(checkout / "ray.sub"), "NeMo-RL ray.sub lacks HANGANG patch")

    require(git_head(paths["automodel"]) == pins.get("AUTOMODEL_COMMIT"), "Automodel checkout does not match pin")
    require(reverse_patch_check(paths["automodel"], repo / "rl-infra/backends/nemo-rl/patches/automodel"), "Automodel patches are missing or stale")
    require(git_head(paths["megatron"]) == pins.get("MEGATRON_COMMIT"), "Megatron checkout does not match pin")
    require(reverse_patch_check(paths["megatron"], repo / "rl-infra/backends/nemo-rl/patches/megatron", use_ledger=True), "Megatron patches are missing or stale")
    require(git_head(paths["bridge"]) == pins.get("BRIDGE_COMMIT"), "Megatron-Bridge checkout does not match pin")

    common = scratch / "nemo-rl-apertus2" / f"apertus-common-{pins['APERTUS_COMMON_COMMIT'][:9]}"
    require(git_head(common) == pins["APERTUS_COMMON_COMMIT"], "apertus-common checkout is missing or does not match pin")
    require((common / "pyproject.toml").is_file(), "apertus-common package metadata is missing")

    gym = paths["gym"]
    require(git_head(gym) == pins.get("GYM_COMMIT"), "NeMo Gym checkout does not match pin")
    try:
        gym_stamp = (gym / ".git/rl-infra-patches").read_text().strip()
    except OSError:
        gym_stamp = ""
    require(gym_stamp == gym_patch_stamp(repo), "NeMo Gym patch stamp is missing or stale")
    for rel in ("resources_servers/ifgym/.ifgym-managed", "responses_api_agents/ifgym_agent/.ifgym-managed", "ifgym-checkers/.ifgym-managed"):
        require((gym / rel).is_file(), f"IFGym staged component marker missing: {rel}")
    for rel in ("resources_servers/ifgym/pyproject.toml", "resources_servers/ifgym/configs/ifgym.yaml", "ifgym-checkers/pyproject.toml"):
        require((gym / rel).is_file(), f"IFGym staged file missing: {rel}")

    require(blob(paths["vllm_runner"]) == pins.get("VLLM_RUNNER_BLOB"), "vLLM runner is missing or has wrong blob")
    require(blob(Path(str(paths["vllm_apertus2"]) + ".orig")) == pins.get("VLLM_APERTUS2_BLOB"), "vLLM Apertus2 source is missing or has wrong blob")
    require(paths["vllm_apertus2"].is_file() and paths["vllm_apertus2"].stat().st_size > 0, "patched vLLM Apertus2 file is missing or empty")
    for patch in sorted((repo / "rl-infra/backends/nemo-rl/patches/vllm").glob("*.patch")):
        require(added_patch_lines_present(patch, paths["vllm_apertus2"]), f"vLLM patch is missing: {patch.name}")

    if errors:
        raise ValueError("; ".join(errors))
    return {
        "status": "ready",
        "env": _env(paths, projects),
        "source": {"nemo_rl_commit": pins["NEMO_RL_COMMIT"], "gym_commit": pins["GYM_COMMIT"], "patch_stack": marker_value},
    }


def _read(path: Path) -> str:
    try:
        return path.read_text(errors="replace")
    except OSError:
        return ""


def _env(paths: dict[str, Path], projects: Path) -> dict[str, str]:
    return {
        "IFGYM_NEMO_RL_DIR": str(paths["checkout"]),
        "IFGYM_PROJECTS_DIR": str(projects),
        "MEGATRON_DIR": str(paths["megatron"]),
        "BRIDGE_DIR": str(paths["bridge"]),
        "VLLM_RUNNER": str(paths["vllm_runner"]),
        "VLLM_APERTUS2": str(paths["vllm_apertus2"]),
    }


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
