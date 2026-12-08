"""Materialize the SwissAI API key as a private NeMo Gym env.yaml overlay."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import stat
import tempfile
from typing import Sequence
import tomllib


try:
    from dotenv import dotenv_values
except ModuleNotFoundError:
    def dotenv_values(path: Path, *, interpolate: bool = False) -> dict[str, str | None]:
        """Parse the quoted KEY=value subset shared by dotenv and TOML using the stdlib."""
        with path.open("rb") as handle:
            return tomllib.load(handle)


def prepare_native_judge_env(
    *,
    dotenv_path: Path,
    secret_root: Path,
    scratch_root: Path,
    runtime_checkout: Path,
    existing_roots: str,
) -> Path:
    """Write the opt-in native judge overlay and private key to Gym env.yaml."""
    expected_root = scratch_root / "ifgym/secrets/nonverifiable"
    if not secret_root.is_absolute():
        raise ValueError("judge env root must be an absolute path")
    if secret_root.is_symlink() or any(
        path.is_symlink()
        for path in (scratch_root, scratch_root / "ifgym", scratch_root / "ifgym/secrets")
    ):
        raise ValueError("judge env path must not traverse symlinks")
    if secret_root.resolve(strict=False) != expected_root.resolve(strict=False):
        raise ValueError("judge env root must be the dedicated IFGym scratch secret directory")
    if dotenv_path.is_symlink():
        raise ValueError("the ignored IFGym .env file must not be a symlink")
    try:
        source_stat = dotenv_path.stat()
    except OSError as error:
        raise ValueError("the ignored IFGym .env file is unavailable") from error
    if not stat.S_ISREG(source_stat.st_mode) or source_stat.st_uid != os.getuid():
        raise ValueError("the IFGym .env must be a regular file owned by the current user")
    if stat.S_IMODE(source_stat.st_mode) & 0o077:
        raise ValueError("the IFGym .env must have private permissions (mode 600)")

    # Gym resolves only the first env.yaml across its search roots. Refuse to mask
    # existing user settings instead of pretending multiple env.yaml files merge.
    candidates = [runtime_checkout / "env.yaml", runtime_checkout / "3rdparty/Gym-workspace/Gym/env.yaml"]
    for value in existing_roots.split(os.pathsep):
        if value:
            candidate_root = Path(value)
            if not candidate_root.is_absolute():
                candidate_root = runtime_checkout / candidate_root
            candidates.append(candidate_root / "env.yaml")
    collisions = sorted({str(path) for path in candidates
                         if path.resolve(strict=False) != (secret_root / "env.yaml").resolve(strict=False)
                         and path.is_file()})
    if collisions:
        raise ValueError("Gym would select another env.yaml before the judge secret; merge settings first: "
                         + ", ".join(collisions))

    try:
        values = dotenv_values(dotenv_path, interpolate=False)
    except Exception as error:  # parser errors must not echo source lines or values
        raise ValueError("could not parse the ignored IFGym .env file") from error
    key = values.get("SWISSAI_RESEARCH_API_KEY")
    if not isinstance(key, str) or not key.strip() or "\n" in key or "\r" in key:
        raise ValueError("SWISSAI_RESEARCH_API_KEY is missing or invalid in the ignored IFGym .env file")

    overlay_path = Path(__file__).resolve().parents[4] / "experts/instruction-following/scripts/configs/non-verifiable.yaml"
    try:
        overlay = json.loads(overlay_path.read_text(encoding="utf-8"))
    except Exception as error:  # static config errors must not echo sensitive values
        raise ValueError("could not parse the tracked native judge config") from error
    if not isinstance(overlay, dict) or "judge_api_key" in overlay:
        raise ValueError("tracked native judge config must be a mapping without secret fields")

    secret_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    root_stat = secret_root.stat()
    if not stat.S_ISDIR(root_stat.st_mode) or root_stat.st_uid != os.getuid():
        raise ValueError("judge env root must be a directory owned by the current user")
    os.chmod(secret_root, 0o700)
    target = secret_root / "env.yaml"
    if target.is_symlink():
        raise ValueError("refusing to replace a symlink at the judge env.yaml path")
    fd, temporary_name = tempfile.mkstemp(prefix=".env.yaml.", dir=secret_root)
    try:
        os.fchmod(fd, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            # JSON is valid YAML and safely quotes arbitrary API-key characters.
            json.dump({"judge_api_key": key.strip(), **overlay}, handle)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    finally:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
    return secret_root


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotenv", type=Path, required=True)
    parser.add_argument("--secret-root", type=Path, required=True)
    parser.add_argument("--scratch-root", type=Path, required=True)
    parser.add_argument("--runtime-checkout", type=Path, required=True)
    parser.add_argument("--existing-roots", default="")
    args = parser.parse_args(argv)
    try:
        prepare_native_judge_env(
            dotenv_path=args.dotenv,
            secret_root=args.secret_root,
            scratch_root=args.scratch_root,
            runtime_checkout=args.runtime_checkout,
            existing_roots=args.existing_roots,
        )
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=__import__("sys").stderr)
        return 1
    print("Prepared private native Gym judge configuration.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
