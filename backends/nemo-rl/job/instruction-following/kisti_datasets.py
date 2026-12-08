"""Versioned shared KISTI cache for IFGym NeMo Gym train/validation data."""
from __future__ import annotations

import fcntl
import hashlib
import importlib.util
import itertools
import json
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Iterable, Iterator


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
PHASES = ("single", "random", "correlated")
SPLITS = ("train", "val", "test")
CACHE_FORMAT_VERSION = 1
LOCK_TIMEOUT_SECONDS = 1800
MANIFEST_NAME = ".ifgym-dataset-cache.json"
READY_NAME = ".ifgym-dataset-cache-ready"


def _source_files(root: Path) -> dict[str, Path]:
    return {f"{phase}/{split}/data.jsonl": root / phase / split / "data.jsonl"
            for phase in PHASES for split in SPLITS}


def _source_manifests(root: Path) -> dict[str, Path]:
    return {phase: root / phase / "split_manifest.json" for phase in PHASES}


def _stat(path: Path) -> dict[str, int]:
    try:
        stat = path.stat()
    except OSError as error:
        raise ValueError(f"required IFGym dataset file is unavailable: {path}") from error
    if not path.is_file() or stat.st_size <= 0:
        raise ValueError(f"required IFGym dataset file is missing or empty: {path}")
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _manifest_counts(path: Path, phase: str,
                     splits: tuple[str, ...] = SPLITS) -> dict[str, dict[str, int]]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read split manifest {path}: {type(error).__name__}") from None
    summaries = manifest.get("summary_per_split") if isinstance(manifest, dict) else None
    declared = manifest.get("n_samples_per_split") if isinstance(manifest, dict) else None
    if not isinstance(summaries, dict) or not isinstance(declared, dict):
        raise ValueError(f"split manifest has no sample summaries: {path}")
    result: dict[str, dict[str, int]] = {}
    for split in splits:
        summary = summaries.get(split)
        if not isinstance(summary, dict):
            raise ValueError(f"split manifest is missing {split} summary: {path}")
        rows = summary.get("n_samples_written")
        declared_rows = declared.get(split)
        turns = (summary.get("n_turns_by_split") or {}).get(phase)
        if type(rows) is not int or rows < 1 or type(declared_rows) is not int or rows != declared_rows:
            raise ValueError(f"split manifest has inconsistent {split} row counts: {path}")
        if not isinstance(turns, list) or len(turns) != rows or any(type(value) is not int or value < 1 for value in turns):
            raise ValueError(f"split manifest has invalid {split} turn counts: {path}")
        result[split] = {"rows": rows, "max_turns": max(turns)}
    return result


def _source_snapshot(root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    root = root.expanduser().resolve()
    inventory: dict[str, dict[str, Any]] = {}
    file_stats = {name: _stat(path) for name, path in _source_files(root).items()}
    manifest_stats = {name: _stat(path) for name, path in _source_manifests(root).items()}
    manifest_counts: dict[str, Any] = {}
    for phase, path in _source_manifests(root).items():
        counts = _manifest_counts(path, phase)
        manifest_counts[phase] = counts
        for split in SPLITS:
            rel = f"{phase}/{split}/data.jsonl"
            inventory.setdefault(phase, {})[split] = {
                **counts[split], **file_stats[rel],
            }
    identity = _cache_source_identity(root, known_counts={phase: manifest_counts[phase] for phase in PHASES})
    return inventory, identity


def _cache_source_identity(root: Path, *, known_counts: dict[str, Any] | None = None) -> dict[str, Any]:
    """Identity for consumed train/validation inputs; tests remain raw and un-copied."""
    root = root.expanduser().resolve()
    files = {
        name: _stat(path) for name, path in _source_files(root).items()
        if Path(name).parts[1] in ("train", "val")
    }
    manifests: dict[str, Any] = {}
    for phase, path in _source_manifests(root).items():
        counts = (known_counts or {}).get(phase)
        if counts is None:
            counts = _manifest_counts(path, phase, splits=("train", "val"))
        manifests[phase] = {split: counts[split] for split in ("train", "val")}
    return {"source_root": str(root), "files": files, "manifests": manifests}


def source_inventory(dataset_root: str | Path) -> dict[str, dict[str, dict[str, int]]]:
    """Return planner counts from the three split manifests plus nine file stats.

    This intentionally does not open or count any raw JSONL. The allocated-job
    builder performs that validation before publishing a cold cache.
    """
    inventory, _ = _source_snapshot(Path(dataset_root))
    return inventory


def _adapter(plan: dict[str, Any]):
    bindings = plan.get("runtime_bindings") or {}
    root = Path(bindings.get("ifgym_root", REPO_ROOT))
    adapter_path = root / "Gym/resources_servers/ifgym/prepare_nemogym_dataset.py"
    if not adapter_path.is_file():
        raise ValueError(f"IFGym NeMo Gym adapter is missing: {adapter_path}")
    spec = importlib.util.spec_from_file_location("ifgym_dataset_cache_adapter", adapter_path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load IFGym NeMo Gym adapter: {adapter_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, hashlib.sha256(adapter_path.read_bytes()).hexdigest()


def _phases_config(plan: dict[str, Any]) -> dict[str, Any]:
    result = {
        "batch_size": plan.get("batch_size"),
        "drop_last": True,
        "phase_order": [phase["name"] for phase in plan.get("phases", [])],
        "final_checkpoint_only": bool(plan.get("final_checkpoint_only")),
        "phases": [
            {key: phase.get(key) for key in ("name", "trained_rows", "dropped_rows", "validation_rows")}
            for phase in plan.get("phases", [])
        ],
    }
    # Keep existing immutable cache identities stable. Ordered periodic runs
    # need their own cache because they also materialize the combined stream.
    if plan.get("ordered_curriculum") and not plan.get("final_checkpoint_only"):
        result["ordered_curriculum"] = True
    return result


def _cache_base(plan: dict[str, Any]) -> Path:
    override = os.environ.get("KISTI_DATASET_CACHE_ROOT")
    if override:
        base = Path(override).expanduser()
    else:
        bindings = plan.get("runtime_bindings") or {}
        scratch = Path(bindings.get("scratch", ""))
        base = scratch / "ifgym/train-val-datasets"
    if not base.is_absolute() or not str(base).startswith("/scratch/"):
        raise ValueError("prepared KISTI dataset cache must be under /scratch (or KISTI_DATASET_CACHE_ROOT)")
    resolved = base.resolve()
    if not str(resolved).startswith("/scratch/"):
        raise ValueError("prepared KISTI dataset cache resolves outside /scratch")
    return resolved


def _resolve_cache_root(plan: dict[str, Any], value: str | Path, version_id: str) -> Path:
    root = Path(value).expanduser().resolve()
    source_name = Path(plan["dataset_root"]).name
    if (not str(root).startswith("/scratch/") or root.name != version_id
            or root.parent.name != source_name):
        raise ValueError("prepared dataset cache path is outside its scratch versioned root")
    return root


def _expected_artifacts(plan: dict[str, Any], root: Path) -> dict[str, str]:
    selected = {phase["name"] for phase in plan.get("phases", [])}
    artifacts: dict[str, str] = {}
    if "single" in selected:
        artifacts["single_train"] = str(root / "single/train.jsonl")
        artifacts["single_validation"] = str(root / "single/validation.jsonl")
    if "multi" in selected:
        artifacts["multi_train"] = str(root / "multi/train.jsonl")
        artifacts["multi_validation"] = str(root / "multi/validation.jsonl")
    if plan.get("execution_phase"):
        artifacts["curriculum_train"] = str(root / "curriculum/train.jsonl")
        artifacts["curriculum_validation"] = str(root / "curriculum/validation.jsonl")
    return artifacts


def _make_fingerprint(plan: dict[str, Any], inventory: dict, source_identity: dict,
                      adapter_sha256: str) -> dict[str, Any]:
    root = Path(plan["dataset_root"]).expanduser().resolve()
    consumed_counts = {
        phase: {split: inventory[phase][split] for split in ("train", "val")}
        for phase in PHASES
    }
    return {
        "format_version": CACHE_FORMAT_VERSION,
        "dataset_root": str(root),
        "source_identity": source_identity,
        "adapter_sha256": adapter_sha256,
        "counts": consumed_counts,
        "training": _phases_config(plan),
    }


def configure_dataset_cache(plan: dict[str, Any]) -> dict[str, Any]:
    """Attach stable cache identity and retarget phase paths; does no JSONL I/O."""
    if plan.get("site") != "hangang":
        raise ValueError("prepared dataset cache is currently supported only on HANGANG")
    root = Path(plan["dataset_root"]).expanduser().resolve()
    inventory, source_identity = _source_snapshot(root)
    adapter, adapter_sha256 = _adapter(plan)
    del adapter
    batch = plan.get("batch_size")
    if type(batch) is not int or batch < 1:
        raise ValueError("prepared dataset cache requires a positive integer batch_size")
    for phase in plan.get("phases", []):
        name = phase.get("name")
        source_phases = ("single",) if name == "single" else ("random", "correlated") if name == "multi" else ()
        if not source_phases:
            raise ValueError(f"unsupported prepared dataset phase: {name}")
        rows = sum(inventory[source]["train"]["rows"] for source in source_phases)
        validation_rows = sum(inventory[source]["val"]["rows"] for source in source_phases)
        if (phase.get("rows") != rows or phase.get("validation_rows") != validation_rows
                or phase.get("trained_rows") != (rows // batch) * batch
                or phase.get("dropped_rows") != rows - phase.get("trained_rows", -1)):
            raise ValueError(f"phase plan counts do not match source manifests for {name}")
    fingerprint = _make_fingerprint(plan, inventory, source_identity, adapter_sha256)
    encoded = json.dumps(fingerprint, sort_keys=True, separators=(",", ":")).encode()
    version_id = hashlib.sha256(encoded).hexdigest()[:24]
    cache_root = _cache_base(plan) / root.name / version_id
    artifacts = _expected_artifacts(plan, cache_root)
    cache_spec = {
        "version_id": version_id,
        "root": str(cache_root),
        "fingerprint": fingerprint,
        "artifacts": artifacts,
    }
    existing = plan.get("dataset_cache")
    if isinstance(existing, dict) and existing.get("version_id"):
        if existing.get("version_id") != version_id or existing.get("fingerprint") != fingerprint:
            raise ValueError("saved prepared dataset cache identity changed; refusing to switch versions on resume")
        # A continuation retains the persisted root even if a process environment
        # now supplies a different optional override.
        existing_root = _resolve_cache_root(plan, existing.get("root", ""), version_id)
        cache_spec["root"] = str(existing_root)
        cache_spec["artifacts"] = _expected_artifacts(plan, existing_root)
    artifacts = cache_spec["artifacts"]
    plan["inventory"] = inventory
    plan["dataset_cache"] = cache_spec
    for phase in plan.get("phases", []):
        name = phase["name"]
        for split, key in (("train", f"{name}_train"), ("validation", f"{name}_validation")):
            if key in artifacts:
                phase[split] = artifacts[key]
    execution = plan.get("execution_phase")
    if execution:
        for split, key in (("train", "curriculum_train"), ("validation", "curriculum_validation")):
            if key in artifacts:
                execution[split] = artifacts[key]
    return cache_spec


def _load_adapter(plan: dict[str, Any]):
    module, _ = _adapter(plan)
    return module


def _rows(path: Path, phase: str, adapter: Any, state: dict[str, Any]) -> Iterator[str]:
    digest = hashlib.sha256()
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            digest.update(line.encode("utf-8"))
            if not line.strip():
                raise ValueError(f"blank row in source dataset {path}:{line_number}")
            try:
                episode = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON in source dataset {path}:{line_number}") from None
            adapter._validate_generated_episode(episode, path, line_number)
            wrapped = adapter.gym_row(episode)
            state["rows"] += 1
            state["max_turns"] = max(state["max_turns"], episode["n_turns"])
            yield json.dumps(wrapped, ensure_ascii=False) + "\n"
    state["sha256"] = digest.hexdigest()


def _write_stream(path: Path, lines: Iterable[str], *, output_hashes: dict[str, str] | None = None,
                  key: str | None = None) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.partial.{os.getpid()}.{uuid.uuid4().hex}")
    count = 0
    digest = hashlib.sha256()
    try:
        with temporary.open("x", encoding="utf-8") as output:
            for line in lines:
                output.write(line)
                digest.update(line.encode("utf-8"))
                count += 1
            output.flush()
            os.fsync(output.fileno())
        if count == 0:
            raise ValueError(f"refusing to publish empty prepared dataset: {path.name}")
        os.replace(temporary, path)
    except BaseException:
        # Keep owned partial output for diagnosis and a later manual decision.
        raise
    if output_hashes is not None and key is not None:
        output_hashes[key] = digest.hexdigest()
    return count


def _interleaved_rows(left: Iterator[str], right: Iterator[str]) -> Iterator[str]:
    for pair in itertools.zip_longest(left, right):
        for line in pair:
            if line is not None:
                yield line


def _write_curriculum(plan: dict[str, Any], artifacts: dict[str, str], stage: Path,
                      output_hashes: dict[str, str], output_counts: dict[str, int]) -> None:
    for split in ("train", "validation"):
        target = Path(artifacts[f"curriculum_{split}"])
        limit_key = "trained_rows" if split == "train" else "validation_rows"

        def joined() -> Iterator[str]:
            for phase in plan.get("phases", []):
                source_path = Path(artifacts[f"{phase['name']}_{split}"])
                remaining = int(phase[limit_key])
                written = 0
                with source_path.open(encoding="utf-8") as source:
                    for line in itertools.islice(source, remaining):
                        if not line.endswith("\n"):
                            raise ValueError(f"unterminated prepared row in {source_path}")
                        yield line
                        written += 1
                if written != remaining:
                    raise ValueError(f"insufficient prepared rows for {phase['name']}/{split}")
        count = _write_stream(target, joined(), output_hashes=output_hashes,
                              key=f"curriculum_{split}")
        output_counts[f"curriculum_{split}"] = count
        expected = sum(int(phase[limit_key]) for phase in plan.get("phases", []))
        if count != expected:
            raise ValueError(f"curriculum {split} row count mismatch: {count} != {expected}")


def _cold_build(plan: dict[str, Any], stage: Path, snapshot: dict, identity: dict) -> dict[str, dict[str, int]]:
    adapter, adapter_sha256 = _adapter(plan)
    if adapter_sha256 != plan["dataset_cache"]["fingerprint"]["adapter_sha256"]:
        raise ValueError("IFGym adapter changed after prepared dataset cache planning")
    source_root = Path(plan["dataset_root"]).expanduser().resolve()
    if _cache_source_identity(source_root) != identity:
        raise ValueError("source dataset files changed before cache preparation began")
    artifacts = _expected_artifacts(plan, stage)
    source_states: dict[str, dict[str, Any]] = {}
    output_counts: dict[str, int] = {}
    output_hashes: dict[str, str] = {}

    # The training cache consumes only train and validation. Test JSONL stays
    # raw and is neither read nor copied by the cache builder.
    requested = {phase["name"] for phase in plan.get("phases", [])}
    for phase in PHASES:
        for split in ("train", "val"):
            state: dict[str, Any] = {"rows": 0, "max_turns": 0}
            source_path = source_root / phase / split / "data.jsonl"
            key = f"{phase}/{split}/data.jsonl"
            if (phase == "single" and "single" not in requested) or (
                phase in ("random", "correlated") and "multi" not in requested
            ):
                for _ in _rows(source_path, phase, adapter, state):
                    pass
            elif phase == "single":
                output_split = "train" if split == "train" else "validation"
                output_key = f"single_{output_split}"
                output_counts[output_key] = _write_stream(
                    Path(artifacts[output_key]), _rows(source_path, phase, adapter, state),
                    output_hashes=output_hashes, key=output_key)
            else:
                # Random/correlated streams are consumed together below.
                continue
            source_states[key] = state

    if "multi" in requested:
        for split in ("train", "val"):
            output_split = "train" if split == "train" else "validation"
            left_state: dict[str, Any] = {"rows": 0, "max_turns": 0}
            right_state: dict[str, Any] = {"rows": 0, "max_turns": 0}
            left = _rows(source_root / "random" / split / "data.jsonl", "random", adapter, left_state)
            right = _rows(source_root / "correlated" / split / "data.jsonl", "correlated", adapter, right_state)
            key = f"multi_{output_split}"
            output_counts[key] = _write_stream(Path(artifacts[key]), _interleaved_rows(left, right),
                                               output_hashes=output_hashes, key=key)
            source_states[f"random/{split}/data.jsonl"] = left_state
            source_states[f"correlated/{split}/data.jsonl"] = right_state

    for phase in PHASES:
        for split in ("train", "val"):
            key = f"{phase}/{split}/data.jsonl"
            state = source_states.get(key)
            if state is None:
                continue
            expected = snapshot[phase][split]
            if {field: state[field] for field in ("rows", "max_turns")} != {
                "rows": expected["rows"], "max_turns": expected["max_turns"]
            }:
                raise ValueError(f"source count/turn metadata changed for {key}")
    if plan.get("execution_phase"):
        _write_curriculum(plan, artifacts, stage, output_hashes, output_counts)

    current_inventory, _ = _source_snapshot(source_root)
    current_identity = _cache_source_identity(source_root)
    current_fingerprint = _make_fingerprint(plan, current_inventory, current_identity,
                                            plan["dataset_cache"]["fingerprint"]["adapter_sha256"])
    if current_fingerprint != plan["dataset_cache"]["fingerprint"]:
        raise ValueError("source dataset or training plan changed while preparing the cache")

    wrapped: dict[str, dict[str, int]] = {}
    for key, raw_path in artifacts.items():
        path = Path(raw_path)
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"prepared dataset artifact is missing or empty: {path}")
        stat = path.stat()
        wrapped[str(path)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    source_hashes = {name: state["sha256"] for name, state in source_states.items()}
    _write_cache_manifest(stage, plan, identity, wrapped, output_counts,
                          source_hashes, output_hashes)
    return wrapped


def _write_cache_manifest(stage: Path, plan: dict[str, Any], source_identity: dict,
                          wrapped: dict[str, dict[str, int]], counts: dict[str, int],
                          source_hashes: dict[str, str], output_hashes: dict[str, str]) -> None:
    spec = plan["dataset_cache"]
    manifest = {
        "format_version": CACHE_FORMAT_VERSION,
        "version_id": spec["version_id"],
        "fingerprint": spec["fingerprint"],
        "source_identity": source_identity,
        "artifacts": {Path(path).relative_to(stage).as_posix(): stat for path, stat in wrapped.items()},
        "row_counts": counts,
        "source_content_sha256": source_hashes,
        "artifact_content_sha256": output_hashes,
    }
    path = stage / MANIFEST_NAME
    temporary = stage / f".{MANIFEST_NAME}.partial.{os.getpid()}.{uuid.uuid4().hex}"
    with temporary.open("x", encoding="utf-8") as output:
        json.dump(manifest, output, sort_keys=True, indent=2)
        output.write("\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(temporary, path)
    ready_tmp = stage / f".{READY_NAME}.partial.{os.getpid()}.{uuid.uuid4().hex}"
    with ready_tmp.open("x", encoding="ascii") as output:
        output.write(f"{spec['version_id']}\n")
        output.flush()
        os.fsync(output.fileno())
    os.replace(ready_tmp, stage / READY_NAME)


def _validate_ready(plan: dict[str, Any], root: Path) -> dict[str, dict[str, int]]:
    spec = plan["dataset_cache"]
    try:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
        marker = (root / READY_NAME).read_text(encoding="ascii").strip()
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(f"prepared dataset cache is unreadable at {root}: {type(error).__name__}") from None
    if (manifest.get("format_version") != CACHE_FORMAT_VERSION
            or manifest.get("version_id") != spec["version_id"]
            or manifest.get("fingerprint") != spec["fingerprint"]
            or marker != spec["version_id"]):
        raise RuntimeError(f"prepared dataset cache identity is invalid at {root}; refusing to mutate it")
    expected = {Path(path).relative_to(root).as_posix() for path in spec["artifacts"].values()}
    actual = set(manifest.get("artifacts", {}))
    if expected != actual:
        raise RuntimeError(f"prepared dataset cache artifact list is invalid at {root}; refusing to mutate it")
    allowed_top = {MANIFEST_NAME, READY_NAME, *(Path(name).parts[0] for name in expected)}
    if {path.name for path in root.iterdir()} != allowed_top:
        raise RuntimeError(f"prepared dataset cache has unrecognized paths at {root}; refusing to mutate it")
    top_entries = list(root.iterdir())
    if any(path.is_symlink() for path in top_entries):
        raise RuntimeError(f"prepared dataset cache contains a symlink at {root}; refusing to mutate it")
    for directory in (path for path in top_entries if path.is_dir()):
        expected_children = {Path(name).parts[1] for name in expected if Path(name).parts[0] == directory.name}
        children = list(directory.iterdir())
        if ({path.name for path in children} != expected_children
                or any(path.is_symlink() or not path.is_file() for path in children)):
            raise RuntimeError(f"prepared dataset cache has unrecognized paths at {directory}; refusing to mutate it")
    wrapped: dict[str, dict[str, int]] = {}
    for relative, expected_stat in manifest["artifacts"].items():
        path = root / relative
        if path.is_symlink():
            raise RuntimeError(f"prepared dataset cache artifact is a symlink: {path}; refusing to mutate it")
        stat = _stat(path)
        if stat != expected_stat:
            raise RuntimeError(f"prepared dataset cache artifact changed: {path}; refusing to mutate it")
        wrapped[str(path)] = stat
    return wrapped


def _lock_exclusive(lock_file: Any, timeout: float = LOCK_TIMEOUT_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while True:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except BlockingIOError:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for prepared dataset cache lock")
            time.sleep(min(1, remaining))


def ensure_prepared_dataset_cache(plan: dict[str, Any]) -> dict[str, dict[str, int]]:
    """Cold-build or warm-validate the immutable cache inside an allocated job."""
    if os.environ.get("IFGYM_KISTI_GPU_JOB") != "1":
        raise RuntimeError("prepared dataset cache must be built or validated inside a HANGANG GPU job")
    if plan.get("site") != "hangang":
        raise ValueError("prepared dataset cache is only supported for HANGANG plans")
    if (type(plan.get("nodes")) is not int or plan["nodes"] < 1
            or type(plan.get("gpus_per_node")) is not int or plan["gpus_per_node"] < 1):
        raise ValueError("prepared dataset cache requires a validated GPU allocation")
    spec = plan.get("dataset_cache")
    if not isinstance(spec, dict) or not spec.get("version_id"):
        raise ValueError("plan has no configured prepared dataset cache")
    root = _resolve_cache_root(plan, spec["root"], spec["version_id"])
    source_root = Path(plan["dataset_root"]).expanduser().resolve()
    # Warm validation touches only the nine source stats, manifest stats, and
    # prepared output stats. It does not parse raw JSONL or hash data content.
    source_identity = spec["fingerprint"]["source_identity"]
    current_identity = _cache_source_identity(source_root)
    if current_identity != source_identity:
        raise ValueError("source dataset files changed after the prepared cache was planned")
    cache_parent = root.parent
    lock_dir = cache_parent / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"{spec['version_id']}.lock"
    with lock_path.open("a") as lock_file:
        try:
            _lock_exclusive(lock_file)
        except TimeoutError as error:
            raise TimeoutError(f"{error}: {lock_path}") from error
        if root.exists():
            if root.is_symlink() or not root.is_dir():
                raise RuntimeError(f"unrecognized prepared cache path {root}; refusing to mutate it")
            return _validate_ready(plan, root)
        stage = cache_parent / f".{spec['version_id']}.partial.{os.getpid()}.{uuid.uuid4().hex}"
        stage.mkdir(parents=True, exist_ok=False)
        inventory = plan.get("inventory")
        if not isinstance(inventory, dict):
            raise ValueError("plan has no source inventory")
        wrapped = _cold_build(plan, stage, inventory, source_identity)
        if root.exists():
            raise RuntimeError(f"prepared cache appeared during build at {root}; preserving partial output")
        os.rename(stage, root)
        return {str(root / Path(path).relative_to(stage)): stat for path, stat in wrapped.items()}
