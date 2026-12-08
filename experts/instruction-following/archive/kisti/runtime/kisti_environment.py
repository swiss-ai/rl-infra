"""Prepare and validate a reusable, shared NeMo Gym server environment.

This helper is intentionally limited to the HANGANG GPU job path. It never
installs into the container's base Python and only repairs cache roots carrying
this helper's incomplete-build marker.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


SERVERS = (
    ("resources_servers", "ifgym"),
    ("responses_api_agents", "ifgym_agent"),
    ("responses_api_models", "vllm_model"),
)
SERVER_ALIASES = (*SERVERS, ("responses_api_models", "openai_model"))
MANIFEST_NAME = ".ifgym-gym-environment.json"
READY_MARKER = ".ifgym-gym-environment-ready"
LOCK_TIMEOUT_SECONDS = 1800


def _run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    try:
        result = subprocess.run(command, cwd=cwd, env=env, check=True, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except subprocess.CalledProcessError as error:
        # Do not echo uv arguments or output: configured index/URL requirements
        # can contain credentials, and the captured resolver output may repeat them.
        operation = _safe_operation(command)
        cause = _safe_failure_cause(error.stdout or error.output or "")
        suffix = f"; {cause}" if cause else ""
        raise RuntimeError(f"{Path(command[0]).name} {operation} failed with exit code {error.returncode}{suffix}") from None
    return result.stdout.strip()


def _safe_operation(command: list[str]) -> str:
    args = command[1:]
    if args[:2] == ["pip", "install"]:
        return "pip install"
    if args[:2] == ["pip", "check"]:
        return "pip check"
    if args and args[0] == "venv":
        return "venv setup"
    if args == ["--version"]:
        return "version check"
    if len(args) >= 3 and args[0] == "-C" and args[2] == "rev-parse":
        return "source revision check"
    return "runtime check"


def _safe_failure_cause(output: str) -> str | None:
    for label in (
        "Disk quota exceeded",
        "No space left on device",
        "Permission denied",
        "No solution found when resolving dependencies",
    ):
        if label in output:
            return label
    match = re.search(r"ModuleNotFoundError:\s+No module named ['\"]([A-Za-z_][A-Za-z0-9_.]*)['\"]", output)
    if match:
        return f"ModuleNotFoundError: No module named '{match.group(1)}'"
    return None


def _source_info(gym: Path) -> dict[str, Any]:
    if not (gym / "pyproject.toml").is_file():
        raise ValueError(f"pinned NeMo Gym source is missing: {gym}")
    commit = _run(["git", "-C", str(gym), "rev-parse", "HEAD"])
    manifests = [
        Path("pyproject.toml"), Path("uv.lock"),
        Path("ifgym-checkers/pyproject.toml"),
        Path("resources_servers/ifgym/pyproject.toml"),
        Path("responses_api_agents/ifgym_agent/pyproject.toml"),
        Path("responses_api_models/vllm_model/pyproject.toml"),
        Path("responses_api_models/openai_model/requirements.txt"),
    ]
    hashes: dict[str, str] = {}
    for relative in manifests:
        path = gym / relative
        if not path.is_file():
            raise ValueError(f"NeMo Gym dependency manifest is missing: {path}")
        hashes[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"commit": commit, "manifest_sha256": hashes}


def _head_server_deps(gym: Path, *, allow_openai_skew: bool = False,
                      configured: list[str] | None = None) -> list[str]:
    # Mirror the pinned Gym parser's head_server_deps construction instead of
    # maintaining separate Ray/OpenAI/telemetry pins in this repository.
    gym_string = str(gym)
    if gym_string not in sys.path:
        sys.path.insert(0, gym_string)
    try:
        from nemo_gym.global_config import (  # type: ignore[import-not-found]
            _nemo_gym_openai_requirement,
            _openai_version_matches_nemo_gym_constraint,
            openai_version,
            ray_version,
        )
        from nemo_gym.telemetry.setup import server_venv_requirements  # type: ignore[import-not-found]
    except Exception as error:
        raise RuntimeError(f"cannot read native NeMo Gym server dependency pins: {error}") from error

    requirements = [f"ray[default]=={ray_version}"]
    if _openai_version_matches_nemo_gym_constraint(openai_version):
        requirements.append(f"openai=={openai_version}")
    elif allow_openai_skew:
        pass
    else:
        constraint = _nemo_gym_openai_requirement()
        raise RuntimeError(
            f"parent OpenAI {openai_version} is incompatible with pinned NeMo Gym constraint "
            f"{constraint}; refusing an unsatisfiable server environment"
        )
    requirements.extend(server_venv_requirements())
    requirements.extend(configured or [])
    return list(dict.fromkeys(requirements))


def _config_server_overrides(config_path: Path) -> tuple[bool, list[str]]:
    """Read only the small Gym server dependency subsection from the recipe."""
    try:
        import yaml
        config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception as error:
        raise ValueError(
            f"cannot read Gym server dependency overrides from {config_path} ({type(error).__name__})"
        ) from None
    if not isinstance(config, dict):
        raise ValueError(f"training config must contain a mapping: {config_path}")
    env = config.get("env") or {}
    gym_config = env.get("nemo_gym") or {} if isinstance(env, dict) else {}
    if not isinstance(gym_config, dict):
        raise ValueError("env.nemo_gym must be a mapping")
    allow_skew = gym_config.get("allow_openai_version_skew", False)
    if type(allow_skew) is not bool:
        raise ValueError("env.nemo_gym.allow_openai_version_skew must be boolean")
    configured = gym_config.get("head_server_deps", [])
    if not isinstance(configured, list) or not all(isinstance(item, str) and item.strip() for item in configured):
        raise ValueError("env.nemo_gym.head_server_deps must be a list of non-empty requirement strings")
    return allow_skew, configured


def _fingerprint(plan: dict[str, Any], gym: Path, requirements: list[str], uv: str) -> dict[str, Any]:
    bindings = plan.get("runtime_bindings") or {}
    container = bindings.get("container_identity")
    if not isinstance(container, dict) or not all(
        key in container for key in ("path", "size", "mtime_ns")
    ):
        raise ValueError("reusable Gym environment needs the plan's container_identity")
    safe_container = {key: container[key] for key in ("path", "size", "mtime_ns")}
    # Index configuration can change package resolution. Hash it for identity,
    # never persist the URL (which may embed credentials) in the cache marker.
    index_hashes = {}
    for name in ("UV_INDEX_URL", "UV_EXTRA_INDEX_URL", "UV_INDEX_STRATEGY"):
        value = os.environ.get(name)
        if value is not None:
            index_hashes[name] = hashlib.sha256(value.encode()).hexdigest()
    overlay = None
    overlay_path = os.environ.get("PYDEPS")
    if overlay_path:
        overlay_root = Path(overlay_path).resolve()
        try:
            stamp = (overlay_root / ".complete").read_bytes()
        except OSError as error:
            raise ValueError(f"driver dependency overlay is incomplete: {overlay_root}") from error
        if not stamp.strip():
            raise ValueError(f"driver dependency overlay has an empty completion stamp: {overlay_root}")
        overlay = {
            "path": str(overlay_root),
            "stamp_sha256": hashlib.sha256(stamp).hexdigest(),
        }
    uv_version = _run([uv, "--version"])
    python = {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "machine": platform.machine(),
        "executable": str(Path(sys.executable).resolve()),
    }
    if sys.version_info[:2] != (3, 12):
        raise ValueError(f"the pinned NeMo Gym servers require Python 3.12; got {python['version']}")
    return {
        "schema": 1,
        "gym": _source_info(gym),
        "head_server_deps_sha256": sorted(hashlib.sha256(item.encode()).hexdigest() for item in requirements),
        "python": python,
        "uv": uv_version,
        "platform": {"system": platform.system(), "machine": platform.machine()},
        "container_identity": safe_container,
        "index_config_sha256": index_hashes,
        # Gym's server processes inherit the driver's import path and dependency overlay.
        "runtime_overlay": overlay,
        "pythonpath_sha256": hashlib.sha256(os.environ.get("PYTHONPATH", "").encode()).hexdigest(),
    }


def _identity_key(fingerprint: dict[str, Any]) -> str:
    encoded = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:24]


def _service_dirs(gym: Path) -> list[Path]:
    paths = [gym / group / name for group, name in SERVERS]
    for path in paths:
        if not (path / "pyproject.toml").is_file():
            raise ValueError(f"NeMo Gym server project is missing: {path}")
    return paths


def _alias_paths(root: Path) -> list[Path]:
    return [root / group / name / ".venv" for group, name in SERVER_ALIASES]


def _write_json_atomic(path: Path, value: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def _validate_ready(root: Path, fingerprint: dict[str, Any], *, uv: str, gym: Path) -> None:
    manifest_path = root / MANIFEST_NAME
    marker = root / READY_MARKER
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"ready Gym environment has invalid metadata at {root}: {error}") from error
    if manifest.get("state") != "ready" or manifest.get("fingerprint") != fingerprint or not marker.is_file():
        raise RuntimeError(f"ready Gym environment fingerprint is invalid at {root}; refusing to mutate it")
    python = root / "bin/python"
    if not python.is_file() or not (root / "bin/activate").is_file():
        raise RuntimeError(f"ready Gym environment is incomplete at {root}; refusing to mutate it")
    for alias in _alias_paths(root):
        if not alias.is_symlink() or alias.resolve() != root.resolve():
            raise RuntimeError(f"ready Gym environment alias is invalid at {alias}; refusing to mutate it")
    _run([uv, "pip", "check", "--python", str(python)])
    probe_env = os.environ.copy()
    probe_env["PYTHONPATH"] = str(gym) + (":" + probe_env["PYTHONPATH"] if probe_env.get("PYTHONPATH") else "")
    probe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    _run([str(python), "-c", _IMPORT_PROBE], env=probe_env)
    if manifest.get("installed_distributions") != _installed_distributions(python):
        raise RuntimeError(f"ready Gym environment package manifest changed at {root}; refusing to mutate it")


_IMPORT_PROBE = """
import os
os.environ['IS_NEMO_GYM_FASTAPI_WORKER'] = '0'
os.environ.pop('IS_NEMO_GYM_FASTAPI_ENTRYPOINT', None)
import importlib.metadata as m
for name in ('nemo-gym', 'gym-resources-servers-ifgym', 'gym-responses-api-agents-ifgym-agent', 'vllm-model', 'ifgym', 'immutabledict', 'ray', 'openai', 'fastapi', 'pydantic', 'uvicorn'):
    m.version(name)
import nemo_gym.cli.setup_command
import nemo_gym.global_config
import resources_servers.ifgym.app
import responses_api_agents.ifgym_agent.app
import responses_api_models.vllm_model.app
import responses_api_models.openai_model.app
""".strip()


def _installed_distributions(python: Path) -> list[str]:
    code = (
        "import importlib.metadata as m, json; "
        "print(json.dumps(sorted('{}=={}'.format(d.metadata.get('Name', ''), d.version) "
        "for d in m.distributions())))"
    )
    output = _run([str(python), "-c", code])
    try:
        values = json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError("could not read the installed Gym environment package manifest") from error
    if not isinstance(values, list) or not all(isinstance(item, str) for item in values):
        raise RuntimeError("installed Gym environment package manifest has an invalid shape")
    return values


def _create_aliases(root: Path) -> None:
    for alias in _alias_paths(root):
        alias.parent.mkdir(parents=True, exist_ok=True)
        if alias.exists() or alias.is_symlink():
            if alias.is_symlink() and alias.resolve() == root.resolve():
                continue
            raise RuntimeError(f"unexpected path blocks Gym environment alias: {alias}")
        alias.symlink_to(os.path.relpath(root, alias.parent), target_is_directory=True)


def _lock_exclusive(lock_file: Any, timeout: float = LOCK_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for reusable Gym environment lock")
            time.sleep(min(1, remaining))


def _build(root: Path, fingerprint: dict[str, Any], gym: Path, requirements: list[str], uv: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / MANIFEST_NAME
    if manifest_path.exists():
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(f"incomplete Gym environment metadata is unreadable at {root}: {error}") from error
        if existing.get("state") != "building" or existing.get("fingerprint") != fingerprint:
            raise RuntimeError(f"incomplete Gym environment metadata does not match at {root}; refusing to mutate it")
    else:
        _write_json_atomic(manifest_path, {"state": "building", "fingerprint": fingerprint})
    _run([uv, "venv", "--seed", "--allow-existing", "--python", sys.executable, str(root)])
    python = root / "bin/python"
    install_env = os.environ.copy()
    install_env["UV_LINK_MODE"] = "hardlink"
    install_env["UV_COMPILE_BYTECODE"] = "0"
    args = [uv, "pip", "install", "--python", str(python)]
    if install_env["UV_LINK_MODE"] == "hardlink":
        args.extend(["--link-mode", "hardlink"])
    for path in _service_dirs(gym):
        args.extend(["-e", str(path)])
    args.extend(requirements)
    _run(args, env=install_env)
    _run([uv, "pip", "check", "--python", str(python)])
    probe_env = install_env.copy()
    probe_env["PYTHONPATH"] = str(gym) + (":" + probe_env["PYTHONPATH"] if probe_env.get("PYTHONPATH") else "")
    probe_env["PYTHONDONTWRITEBYTECODE"] = "1"
    _run([str(python), "-c", _IMPORT_PROBE], env=probe_env)
    _create_aliases(root)
    distributions = _installed_distributions(python)
    (root / READY_MARKER).write_text("ready\n", encoding="ascii")
    _write_json_atomic(root / MANIFEST_NAME, {
        "state": "ready", "fingerprint": fingerprint,
        "installed_distributions": distributions,
        "validated_at_unix": int(time.time()),
    })


def prepare_reusable_gym_environment(plan: dict[str, Any], config_path: str | Path) -> Path:
    """Build or validate a shared Gym venv and return its root for native Gym aliases."""
    if os.environ.get("IFGYM_KISTI_GPU_JOB") != "1":
        raise RuntimeError("reusable Gym environments may only be prepared inside a validated HANGANG GPU job")
    if plan.get("site") != "hangang" or plan.get("model") not in {"apertus8b", "chonk-v3", "chonk-v3-14n"}:
        raise ValueError("reusable Gym environment requires a HANGANG Apertus 8B or Chonk plan")
    if type(plan.get("nodes")) is not int or plan["nodes"] < 1 or type(plan.get("gpus_per_node")) is not int or plan["gpus_per_node"] < 1:
        raise ValueError("reusable Gym environment requires a validated GPU allocation")
    bindings = plan.get("runtime_bindings") or {}
    checkout = Path(bindings.get("prepared_checkout", ""))
    gym = checkout / "3rdparty/Gym-workspace/Gym"
    config_path = Path(config_path)
    if not config_path.is_file():
        raise ValueError(f"training config is missing: {config_path}")
    uv = shutil.which("uv")
    if not uv:
        raise RuntimeError("uv is not available in the HANGANG container")
    allow_openai_skew, configured_deps = _config_server_overrides(config_path)
    requirements = _head_server_deps(gym, allow_openai_skew=allow_openai_skew,
                                      configured=configured_deps)
    fingerprint = _fingerprint(plan, gym, requirements, uv)
    key = _identity_key(fingerprint)
    scratch = Path(bindings.get("scratch", ""))
    if not str(scratch) or not scratch.is_absolute() or not str(scratch).startswith("/scratch/"):
        raise ValueError("reusable Gym environment requires a user-owned /scratch root")
    parent = scratch / "nemo-rl-apertus2" / "gym-venvs" / "shared"
    root = parent / key
    lock_dir = parent / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{key}.lock"
    with lock_path.open("a") as lock_file:
        try:
            _lock_exclusive(lock_file)
        except TimeoutError as error:
            raise TimeoutError(f"{error}: {lock_path}") from error
        if root.exists():
            manifest_path = root / MANIFEST_NAME
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                raise RuntimeError(f"unrecognized existing Gym environment root: {root}; refusing to mutate it")
            if manifest.get("state") == "ready":
                _validate_ready(root, fingerprint, uv=uv, gym=gym)
                return root
            if manifest.get("state") != "building" or manifest.get("fingerprint") != fingerprint:
                raise RuntimeError(f"unrecognized or mismatched incomplete Gym environment root: {root}; refusing to mutate it")
        else:
            root.mkdir(parents=True)
        _build(root, fingerprint, gym, requirements, uv)
    return root
