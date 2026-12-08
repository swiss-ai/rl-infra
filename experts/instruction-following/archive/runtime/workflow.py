#!/usr/bin/env python3
"""Plan or submit IFGym's single -> mixed multi-turn curriculum."""
from __future__ import annotations

import argparse
from typing import Sequence
import getpass
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from cluster_limits import query_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from prepare_datasets import merge_interleaved_jsonl

HERE = Path(__file__).resolve().parent
INFRA = HERE.parents[3]
ROOT = INFRA.parent
TRANSFER = ROOT / "kisti-docs/ifgym/transfer"
SOURCE_PHASES = ("single", "random", "correlated")
PHASES = ("single", "multi")
STORE_RUNS = Path(f"/capstor/store/cscs/swissai/infra01/users/{getpass.getuser()}/ifgym/runs")
STORE_DATASETS = Path(f"/capstor/store/cscs/swissai/infra01/users/{getpass.getuser()}/datasets/ifgym")
HANGANG_ARCHIVE = Path("/appsdata")
MODELS = {
    "apertus8b": "../../dev/apertus8b-debug.yaml",
    "chonk-v3": "../../base.yaml",
    "chonk-v3-14n": "../../dev/chonk-v3-14n.yaml",
}


def adapter():
    spec = importlib.util.spec_from_file_location(
        "ifgym_adapter", ROOT / "Gym/resources_servers/ifgym/prepare_nemogym_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            json.dump(value, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def clock(seconds: int, *, nemo: bool = False) -> str:
    days, remaining = divmod(seconds, 86400)
    hours, remaining = divmod(remaining, 3600)
    minutes, seconds = divmod(remaining, 60)
    return f"{days:02d}:{hours:02d}:{minutes:02d}:{seconds:02d}" if nemo else f"{days}-{hours:02d}:{minutes:02d}:{seconds:02d}"


def inventory(root: Path) -> dict:
    """Read counts and structural validity without emitting conversation content."""
    validate = adapter()._validate_generated_episode
    result = {}
    for phase in SOURCE_PHASES:
        result[phase] = {}
        for split in ("train", "val", "test"):
            path = root / phase / split / "data.jsonl"
            count, max_turns = 0, 0
            before = path.stat()
            with path.open() as source:
                for line_number, line in enumerate(source, 1):
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        raise ValueError(f"invalid JSON at {path}:{line_number}") from None
                    validate(row, path, line_number)
                    count += 1
                    max_turns = max(max_turns, row["n_turns"])
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError(f"source changed during inspection: {path}")
            if not count:
                raise ValueError(f"empty split: {path}")
            result[phase][split] = {"rows": count, "max_turns": max_turns,
                                    "bytes": after.st_size, "mtime_ns": after.st_mtime_ns}
    return result


def add_archived_kisti_support() -> None:
    """Expose optional historical site helpers only when a KISTI feature is requested."""
    path = str(HERE.parents[1] / 'archive/kisti/runtime')
    if path not in sys.path:
        sys.path.insert(0, path)


def planning_inventory(root: Path, *, shared_dataset_cache: bool) -> dict:
    """Use split metadata for KISTI cache plans; retain full validation elsewhere."""
    if shared_dataset_cache:
        add_archived_kisti_support()
        from kisti_datasets import source_inventory
        return source_inventory(root)
    return inventory(root)


def restore_dataset_cache_paths(plan: dict, dataset_cache: dict) -> None:
    """Restore a saved immutable cache version when resuming that run."""
    artifacts = dataset_cache.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError("saved shared dataset cache has no artifact mapping")
    for phase in plan["phases"]:
        name = phase["name"]
        for split in ("train", "validation"):
            key = f"{name}_{split}"
            if key not in artifacts:
                raise ValueError(f"saved shared dataset cache is missing {key}")
            phase[split] = artifacts[key]
    execution = plan.get("execution_phase")
    if execution:
        for split in ("train", "validation"):
            key = f"curriculum_{split}"
            if key not in artifacts:
                raise ValueError(f"saved shared dataset cache is missing {key}")
            execution[split] = artifacts[key]
    plan["dataset_cache"] = dataset_cache


def configure_shared_dataset_cache(plan: dict) -> dict | None:
    """Set run-independent artifact paths for a newly planned cache-backed run."""
    if not plan.get("shared_dataset_cache"):
        return None
    add_archived_kisti_support()
    from kisti_datasets import configure_dataset_cache
    spec = configure_dataset_cache(plan)
    if not isinstance(spec, dict) or not spec.get("version_id") or not isinstance(spec.get("artifacts"), dict):
        raise ValueError("dataset cache configuration did not return a versioned artifact mapping")
    plan["dataset_cache"] = spec
    return spec




def validate_resume_order(saved_order: list[str], requested_order: list[str], completed_dir: Path) -> bool:
    """Return whether this resume appends phases; require saved phases complete only then."""
    if saved_order == requested_order:
        return False
    if requested_order[:len(saved_order)] != saved_order:
        raise ValueError("resume may only append phases after the saved phase order")
    for phase_name in saved_order:
        if not (completed_dir / f"{phase_name}.json").is_file():
            raise ValueError(f"cannot extend curriculum before phase {phase_name!r} is complete")
    return True


def prepare_ordered_curriculum(plan: dict) -> None:
    """Join full training batches in phase order; evaluation covers both groups."""
    import itertools
    execution = plan.get("execution_phase")
    if not execution:
        return
    for split in ("train", "validation"):
        destination = Path(execution[split])
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x") as target:
            for phase in plan["phases"]:
                limit = phase["trained_rows"] if split == "train" else phase["validation_rows"]
                with Path(phase[split]).open() as source:
                    count = 0
                    for line in itertools.islice(source, limit):
                        target.write(line)
                        count += 1
                    if count != limit:
                        raise ValueError(f"insufficient wrapped rows for {phase['name']}/{split}")
        stat = destination.stat()
        plan["wrapped_inventory"][str(destination)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def is_store_path(path: Path) -> bool:
    resolved = path.expanduser().resolve()
    return Path("/capstor/store") in resolved.parents or resolved == Path("/capstor/store")


def default_output_root() -> Path:
    override = os.environ.get("IFGYM_OUTPUT_ROOT")
    if override:
        return Path(override)
    if os.environ.get("SITE", "cscs").lower() == "hangang":
        return _scratch_root() / "ifgym/runs"
    return Path(f"/iopsstor/scratch/cscs/{os.environ['USER']}/ifgym/runs")


def checkpoint_root(args, run_dir: Path, site: str, saved_plan: dict | None = None) -> Path:
    if saved_plan is not None:
        saved_root = saved_plan.get("checkpoint_root")
        return Path(saved_root) if saved_root else Path(saved_plan.get("run_dir", str(run_dir))) / "checkpoints"
    if site == "hangang":
        return run_dir / "checkpoints"
    explicit = getattr(args, "checkpoint_root", None)
    if explicit:
        return Path(explicit).expanduser().resolve()
    base = os.environ.get("NEMO_RL_CHECKPOINT_ROOT") or (
        f"/capstor/scratch/cscs/{os.environ.get('USER', getpass.getuser())}/ifgym/checkpoints"
    )
    return Path(base).expanduser().resolve() / args.run_id


def staged_apertus_path() -> Path:
    scratch = _scratch_root()
    configured = (os.environ.get("IFGYM_APERTUS_MODEL_DIR")
                  or os.environ.get("IFGYM_APERTUS_MODEL_PATH"))
    return Path(configured) if configured else scratch / "models/Apertus-8B-Instruct-2509"


def _site() -> str:
    site = os.environ.get("SITE", "alps").lower()
    return "alps" if site == "cscs" else site


def _scratch_root() -> Path:
    user = os.environ.get("USER", getpass.getuser())
    default = f"/scratch/{user}" if _site() == "hangang" else f"/iopsstor/scratch/cscs/{user}"
    configured = os.environ.get("SCRATCH")
    if configured and (_site() != "hangang" or configured.startswith("/scratch/")):
        return Path(configured)
    return Path(default)


def _job_seconds(value: str) -> int:
    from cluster_limits import _seconds
    seconds = _seconds(value)
    if seconds is None or seconds <= 0:
        raise ValueError("job time must be a finite positive Slurm duration")
    return seconds


def require_scratch_run(path: Path) -> None:
    if is_store_path(path):
        raise ValueError(
            f"training output is under read-only Store: {path}. Stage the existing run back to "
            "/iopsstor/scratch/cscs/$USER/ifgym/runs (or set IFGYM_OUTPUT_ROOT) before resuming; "
            "existing checkpoints were not moved or modified."
        )
    if _site() == "hangang":
        scratch = _scratch_root().resolve()
        resolved = path.expanduser().resolve()
        if resolved != scratch and scratch not in resolved.parents:
            raise ValueError(f"HANGANG run outputs must be under {scratch}: {path}")


def _merge_yaml(base: dict, overlay: dict) -> dict:
    merged = dict(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and value.get("_override_") is True:
            merged[key] = {k: v for k, v in value.items() if k != "_override_"}
        elif isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_yaml(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_tree(path: Path, prepared_checkout: Path, seen: set[Path] | None = None) -> dict:
    """Resolve the simple string defaults used by IFGym recipes without importing NeMo-RL."""
    import yaml

    path = path.resolve()
    seen = set() if seen is None else seen
    if path in seen:
        raise ValueError(f"cyclic YAML defaults: {path}")
    seen.add(path)
    document = yaml.safe_load(path.read_text()) or {}
    defaults = document.pop("defaults", [])
    if isinstance(defaults, str):
        defaults = [defaults]
    if not isinstance(defaults, list):
        raise ValueError(f"unsupported defaults declaration in {path}")
    merged = {}
    for item in defaults:
        if item == "_self_":
            continue
        if not isinstance(item, str):
            raise ValueError(f"unsupported defaults entry in {path}: {item!r}")
        if item.startswith("/opt/nemo-rl/"):
            parent = prepared_checkout / item.removeprefix("/opt/nemo-rl/")
        elif item.startswith("/"):
            parent = Path(item)
        else:
            parent = path.parent / item
        merged = _merge_yaml(merged, _load_config_tree(parent, prepared_checkout, seen))
    seen.remove(path)
    return _merge_yaml(merged, document)


def effective_config(recipe: Path, prepared_checkout: Path) -> dict:
    """Merge NeMo-RL defaults, the selected recipe, and shared IFGym task settings."""
    import yaml

    task = _load_config_tree(recipe, prepared_checkout)
    training = _load_config_tree(INFRA / task["recipe"], prepared_checkout)
    main = _load_config_tree(INFRA / "experts/main.yaml", prepared_checkout)

    def compose(path: Path, initial: dict) -> dict:
        document = yaml.safe_load(path.read_text()) or {}
        defaults = document.pop("defaults", [])
        if isinstance(defaults, str):
            defaults = [defaults]
        for parent in defaults:
            initial = compose(path.parent / parent, initial)
        return _merge_yaml(initial, document)

    return {key: value for key, value in compose(recipe, _merge_yaml(training, main)).items()
            if key not in {"recipe", "size", "context", "job_time", "script", "pydeps", "context_parallel", "nodes"}}



def config_value(config: dict, *path: str):
    value = config
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise ValueError(f"selected YAML is missing {'/'.join(path)}")
        value = value[key]
    return value


def quota_snapshot(output: str, mount: str) -> dict:
    """Parse lfs quota's numeric (non-human-readable) filesystem row."""
    lines = output.splitlines()
    for index, line in enumerate(lines):
        fields = line.split()
        if fields and fields[0] == mount:
            if len(fields) == 1 and index + 1 < len(lines):
                fields.extend(lines[index + 1].split())
            if len(fields) < 9:
                break
            used_kib, limit_kib = int(fields[1].rstrip("*")), int(fields[3])
            used_files, limit_files = int(fields[5].rstrip("*")), int(fields[7])
            if not limit_kib or not limit_files:
                raise ValueError("missing finite group quota")
            return {"free_bytes": max(0, limit_kib - used_kib) * 1024,
                    "free_files": max(0, limit_files - used_files),
                    "used_kib": used_kib, "limit_kib": limit_kib,
                    "used_files": used_files, "limit_files": limit_files}
    raise ValueError(f"unrecognized lfs quota output for {mount}")


def check_hangang_storage(plan: dict) -> dict:
    """Fail closed before creating run output or submitting a quota-risky job."""
    index = Path(plan["model_path"]) / "model.safetensors.index.json"
    model_bytes = int(json.loads(index.read_text())["metadata"]["total_size"])
    # BF16 weights + FP32 master weights + two FP32 Adam moments, 20% headroom.
    # This is a planning allowance, not a measured optimizer-state size.
    if plan.get("final_checkpoint_only"):
        checkpoint_count = 1
    elif plan.get("checkpoint_retention_scope") == "run":
        # Native retention prunes after publishing a write: two finalized saves
        # plus the in-flight save must fit at once.
        checkpoint_count = plan["checkpoint_keep_latest"] + 1
    else:
        checkpoint_count = len(plan["phases"])
    bytes_per_write = model_bytes * 7 * 6 // 5
    required = bytes_per_write * checkpoint_count
    retained = 0
    if plan.get("checkpoint_retention_scope") == "run":
        root = Path(plan["execution_phase"]["checkpoint_dir"])
        if any(path.is_symlink() for path in root.glob("step_*")):
            raise ValueError(f"checkpoint directories may not be symlinks: {root}")
        finalized = sorted(
            (path for path in root.glob("step_*")
             if path.is_dir() and path.name[5:].isdigit()),
            key=lambda path: int(path.name[5:]), reverse=True)
        retained = min(len(finalized), plan["checkpoint_keep_latest"])
    required_free = bytes_per_write * max(0, checkpoint_count - retained)
    inode_budget = plan.get("setup_inode_budget")
    result = {"required_checkpoint_bytes_per_run": required, "scratch_inode_reserve": inode_budget,
              "checkpoint_write_slots": checkpoint_count,
              "checkpoint_bytes_per_write": bytes_per_write,
              "retained_finalized_checkpoints": retained,
              "required_free_checkpoint_bytes": required_free,
              "estimate": "BF16 weights + FP32 master weights and Adam moments per write slot, with 20% headroom"}
    for mount in ("/scratch", "/appsdata"):
        try:
            output = subprocess.run(["lfs", "quota", "-g", plan["account"], mount],
                                    capture_output=True, text=True, check=True, timeout=15).stdout
            snapshot = quota_snapshot(output, mount)
            result[mount] = snapshot
            free_allowance = required_free if mount == "/scratch" else required
            if snapshot["free_bytes"] < free_allowance and (mount == "/scratch" or not plan.get("allow_unarchived")):
                plan["blockers"].append(
                    f"{mount}: {snapshot['free_bytes'] // 2**30} GiB free; "
                    f"checkpoint planning allowance needs {free_allowance // 2**30} GiB free")
            if mount == "/scratch":
                if inode_budget is None:
                    plan["blockers"].append(
                        "Gym setup inode budget is unmeasured; audit the environments before submission")
                elif snapshot["free_files"] < inode_budget:
                    plan["blockers"].append(
                        f"/scratch: {snapshot['free_files']} free inodes; "
                        f"the audited setup/output budget requires {inode_budget}")
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
            message = f"cannot verify {mount} group quota: {error}"
            if mount == "/appsdata" and plan.get("allow_unarchived"):
                result.setdefault("warnings", []).append(message)
            else:
                plan["blockers"].append(message)
    archive = result.get("/appsdata")
    result["archive_fits_estimate"] = bool(archive and archive["free_bytes"] >= required)
    plan["archive_status"] = ("unarchived" if plan.get("allow_unarchived") and
                              not result["archive_fits_estimate"] else "pending_approval")
    return result


def validate_recovery_resume(saved: dict, requested: dict) -> None:
    """Reject setup drift and preserve resolved runtime state for rolling runs."""
    if saved.get("checkpoint_retention_scope") != "run":
        return
    if not saved.get("training_config_sha256"):
        raise ValueError("saved recovery plan is missing training_config_sha256")
    for key in (
            "training_config_sha256", "model_path", "prepared_checkout", "nodes", "gpus_per_node",
            "validation_file", "validation_file_sha256",
            "async_mode", "max_total_sequence_length", "max_new_tokens", "packing_budgets",
            "batch_size", "num_generations_per_prompt", "train_global_batch_size",
            "ordered_curriculum", "checkpoint_retention_scope", "checkpoint_keep_latest"):
        if saved.get(key) != requested.get(key):
            raise ValueError(f"resume configuration changed: {key}")
    if ((saved.get("execution_phase") or {}).get("checkpoint_dir") !=
            (requested.get("execution_phase") or {}).get("checkpoint_dir")):
        raise ValueError("resume configuration changed: execution_phase.checkpoint_dir")
    saved_bindings = saved.get("runtime_bindings") or {}
    requested_bindings = requested.get("runtime_bindings") or {}
    for key in ("projects_dir", "nemo_rl_dir", "ifgym_root", "container_identity", "edf_name"):
        if saved_bindings.get(key) != requested_bindings.get(key):
            raise ValueError(f"resume configuration changed: runtime_bindings.{key}")
    # Saved bindings include the validated Gym environment selected in the
    # allocation; newly planned defaults must not discard that resolved setup.
    requested["runtime_bindings"] = dict(saved_bindings)


def make_plan(args, counts: dict, limits: dict, saved_plan: dict | None = None) -> dict:
    recipe = MODELS[args.model]
    import yaml
    scratch = _scratch_root()
    site = getattr(args, "site", _site())
    site = "alps" if site == "cscs" else site
    family = "apertus8b" if args.model == "apertus8b" else "chonk"
    checkout = Path(os.environ.get("IFGYM_NEMO_RL_DIR", str(
        scratch / f"ifgym-nemo-rl-{'8b' if family == 'apertus8b' else 'chonk'}-rollouts/nemo-rl"
    )))
    saved_bindings = (saved_plan or {}).get("runtime_bindings") or {}
    if saved_plan is not None:
        checkout = Path(saved_plan.get("prepared_checkout") or saved_bindings.get("nemo_rl_dir") or checkout)
    runtime_bindings = {
        "ifgym_root": os.environ.get("IFGYM_ROOT", str(ROOT)),
        "prepared_checkout": str(checkout),
        "projects_dir": os.environ.get("IFGYM_PROJECTS_DIR", str(scratch / "ifgym-nemo-rl")),
        "nemo_rl_dir": str(checkout),
        "edf_name": os.environ.get(
            "IFGYM_EDF_NAME", f"nemo-rl-ifgym-{'apertus8b' if family == 'apertus8b' else 'chonk'}-rollouts"
        ),
        "scratch": str(scratch),
        "site": site,
        "uv_link_mode": "hardlink" if site == "hangang" and family == "apertus8b" else "copy",
        "chonk_model_dir": os.environ.get("IFGYM_CHONK_MODEL_DIR", str(scratch / "models/apertus2-chonk-lc-iter3576")),
        "gym_venv_dir": None,
        "wandb_key_file": os.environ.get("WANDB_KEY_FILE", str(Path.home() / ".wandb_api_key")),
    }
    runtime_bindings.update(saved_bindings)
    recipe_data = effective_config(HERE / recipe, checkout)
    if args.model.startswith("chonk-v3") and not os.environ.get("IFGYM_CHONK_MODEL_DIR") and not (saved_plan or {}).get("model_path"):
        if site == "hangang":
            raise ValueError("KISTI Chonk v3 requires an explicit IFGYM_CHONK_MODEL_DIR")
        runtime_bindings["chonk_model_dir"] = str(config_value(recipe_data, "sft_export"))
    training_config_sha256 = hashlib.sha256(json.dumps(recipe_data, sort_keys=True).encode()).hexdigest()
    nodes = config_value(recipe_data, "cluster", "num_nodes")
    gpus_per_node = config_value(recipe_data, "cluster", "gpus_per_node")
    if any(type(value) is not int or value < 1 for value in (nodes, gpus_per_node)):
        raise ValueError(f"cluster node and GPU counts must be positive integers in {HERE / recipe}")
    max_total_sequence_length = config_value(recipe_data, "policy", "max_total_sequence_length")
    if (
        isinstance(max_total_sequence_length, bool)
        or not isinstance(max_total_sequence_length, int)
        or max_total_sequence_length <= 0
    ):
        raise ValueError(f"policy.max_total_sequence_length must be a positive integer in {HERE / recipe}")
    batch = config_value(recipe_data, "grpo", "num_prompts_per_step")
    generations = config_value(recipe_data, "grpo", "num_generations_per_prompt")
    validation_period = config_value(recipe_data, "grpo", "val_period")
    async_mode = config_value(recipe_data, "grpo", "async_grpo", "enabled")
    if type(async_mode) is not bool:
        raise ValueError("grpo.async_grpo.enabled must be a boolean in the selected IFGym YAML")
    save_period = config_value(recipe_data, "checkpointing", "save_period")
    max_new_tokens = config_value(recipe_data, "policy", "generation", "max_new_tokens")
    keep_top_k = config_value(recipe_data, "checkpointing", "keep_top_k")
    if any(type(value) is not int or value < 1 for value in (batch, generations, validation_period, save_period, max_new_tokens)):
        raise ValueError(f"invalid positive integer training settings in {HERE / recipe}")
    train_global_batch = config_value(recipe_data, "policy", "train_global_batch_size")
    if type(train_global_batch) is not int or train_global_batch < 1:
        raise ValueError("policy.train_global_batch_size must be a positive integer")
    rollout_batch = batch * generations
    if max(rollout_batch, train_global_batch) % min(rollout_batch, train_global_batch):
        raise ValueError("rollout groups and policy.train_global_batch_size must form complete integer groups")
    shuffle = config_value(recipe_data, "data", "shuffle")
    if type(shuffle) is not bool:
        raise ValueError("data.shuffle must be a boolean in the selected IFGym YAML")
    if shuffle:
        raise ValueError("IFGym data.shuffle must be false to preserve deterministic sample coverage")
    for path in (("data", "train", "dataset_name"), ("data", "validation", "dataset_name")):
        if config_value(recipe_data, *path) != "NemoGymDataset":
            raise ValueError(f"{'/'.join(path)} must be NemoGymDataset in the selected IFGym YAML")
    run_dir = args.output_root.resolve() / args.run_id
    checkpoints_root = checkpoint_root(args, run_dir, site, saved_plan)
    saved_phases = {phase["name"]: phase for phase in (saved_plan or {}).get("phases", [])}
    blockers = []
    packing_budgets = None
    packing = config_value(recipe_data, "policy", "sequence_packing")
    if packing.get("enabled"):
        packing_budgets = {key: int(packing[key]) for key in ("train_mb_tokens", "logprob_mb_tokens")}
        if min(packing_budgets.values()) < max_total_sequence_length:
            blockers.append(
                f"Configured sequence length {max_total_sequence_length} exceeds Chonk packing capacities: "
                f"{packing_budgets}."
            )
    if limits["max_nodes"] is not None and nodes > limits["max_nodes"]:
        blockers.append(f"{args.model} requests {nodes} nodes; {args.partition} permits {limits['max_nodes']}. "
                        "A separate Chonk recipe with at most 3 trainer nodes and 1 generation node, reduced expert parallelism, "
                        "and a memory check is needed before Chonk can use debug.")
    validation_file = getattr(args, "validation_file", None)
    validation_file_rows = None
    if validation_file is not None:
        validation_file = Path(validation_file).expanduser().resolve()
        if not validation_file.is_file():
            raise ValueError(f"validation file does not exist: {validation_file}")
        with validation_file.open() as source:
            validation_file_rows = sum(1 for line in source if line.strip())
        if validation_file_rows == 0:
            raise ValueError(f"validation file is empty: {validation_file}")
    phase_order = tuple(getattr(args, "phases", PHASES))
    phases, cumulative = [], 0
    for phase_index, phase in enumerate(phase_order):
        source_phases = ("single",) if phase == "single" else ("random", "correlated")
        n = sum(counts[source]["train"]["rows"] for source in source_phases)
        validation_rows = sum(counts[source]["val"]["rows"] for source in source_phases)
        effective_validation_rows = validation_file_rows if validation_file_rows is not None else validation_rows
        test_rows = sum(counts[source]["test"]["rows"] for source in source_phases)
        steps = n // batch
        trained_rows = steps * batch
        dropped_rows = n - trained_rows
        if not steps:
            blockers.append(f"{phase}: {n} training rows are fewer than one full batch of {batch}.")
        checkpoint_dir = Path(saved_phases.get(phase, {}).get("checkpoint_dir") or checkpoints_root / phase)
        checkpoints = [p for p in checkpoint_dir.glob("step_*") if p.name[5:].isdigit()]
        current_checkpoint = max(checkpoints, key=lambda p: int(p.name[5:]), default=None)
        phases.append({"name": phase, "rows": n, "trained_rows": trained_rows,
                       "dropped_rows": dropped_rows, "validation_rows": validation_rows,
                       "effective_validation_rows": effective_validation_rows,
                       "test_rows": test_rows, "minimum_steps": steps,
                       "start_step": cumulative, "target_step": cumulative + steps,
                       "train": str(run_dir / "datasets" / phase / "train.jsonl"),
                       "validation": str(run_dir / "datasets" / phase / "validation.jsonl"),
                       "checkpoint_dir": str(checkpoint_dir),
                       "current_checkpoint": str(current_checkpoint) if current_checkpoint else None,
                       "initial_resume_source": ("base model" if phase_index == 0 else
                                                 str(Path(phases[-1]["checkpoint_dir"]) / "step_<final>")),
                       "resume": "latest full-state checkpoint in phase; otherwise previous phase final checkpoint"})
        cumulative += steps
    requested_seconds = getattr(args, "requested_job_seconds", None)
    seconds = requested_seconds if requested_seconds is not None else limits["job_seconds"]
    if seconds is None:
        seconds = 12 * 3600
    if limits["job_seconds"] is not None:
        seconds = min(seconds, limits["job_seconds"])
    if seconds is None or seconds <= 1200:
        raise ValueError("a finite allocation longer than the 20-minute save margin is required")
    checkpointing = config_value(recipe_data, "checkpointing")
    if checkpointing.get("enabled") is not True or checkpointing.get("save_optimizer") is not True:
        raise ValueError("selected IFGym YAML must enable full-state optimizer checkpoints")
    if config_value(recipe_data, "logger", "wandb_enabled") is not True:
        raise ValueError("selected IFGym YAML must enable W&B logging")
    if config_value(recipe_data, "logger", "wandb", "log_nemo_gym_full_result_tables") is not True:
        raise ValueError("selected IFGym YAML must enable full W&B rollout result tables")
    if config_value(recipe_data, "env", "should_log_nemo_gym_responses") is not False:
        raise ValueError("selected IFGym YAML must disable verbose Gym response logging")
    if config_value(recipe_data, "data", "num_workers") != 0:
        raise ValueError("selected IFGym YAML must set data.num_workers=0")
    if config_value(recipe_data, "data", "max_input_seq_length") is not None:
        raise ValueError("selected IFGym YAML must leave data.max_input_seq_length unset")
    megatron = ((recipe_data.get("policy") or {}).get("megatron_cfg") or {})
    scheduler_enabled = bool(megatron.get("enabled", False))
    scheduler_horizon = cumulative if scheduler_enabled else "configured by policy scheduler"
    model_path = staged_apertus_path() if family == "apertus8b" else Path(runtime_bindings["chonk_model_dir"])
    if (saved_plan or {}).get("model_path"):
        model_path = Path(saved_plan["model_path"])
        if family == "chonk":
            runtime_bindings["chonk_model_dir"] = str(model_path)
    archive_root = (os.environ.get("IFGYM_ARCHIVE_ROOT") or
                    str(HANGANG_ARCHIVE / os.environ.get("USER", getpass.getuser()) / "ifgym/runs")) if site == "hangang" else str(STORE_RUNS)
    single_allocation = bool(getattr(args, "single_allocation", False))
    final_only = bool(getattr(args, "final_checkpoint_only", False))
    # Existing manifests retain their saved layout; fresh HANGANG runs use one
    # ordered stream and one checkpoint root throughout the curriculum.
    ordered_curriculum = bool(getattr(args, "ordered_curriculum", site == "hangang")) or final_only
    eager_vllm = bool(getattr(args, "eager_vllm", False))
    reusable_gym_environment = bool(getattr(args, "reusable_gym_environment", False))
    shared_dataset_cache = bool(getattr(args, "shared_dataset_cache", False))
    container_identity = None
    if reusable_gym_environment:
        image_value = os.environ.get("APERTUS2_IMAGE_WORK") or os.environ.get("IMAGE_WORK")
        if not image_value:
            raise ValueError("reusable Gym environment requires APERTUS2_IMAGE_WORK for a stable image identity")
        image_path = Path(image_value).expanduser().resolve()
        try:
            image_stat = image_path.stat()
        except OSError as error:
            raise ValueError(f"cannot identify the configured HANGANG container image: {image_path}: {error}") from error
        if not image_path.is_file() or image_stat.st_size <= 0:
            raise ValueError(f"configured HANGANG container image is missing or empty: {image_path}")
        container_identity = {"path": str(image_path), "size": image_stat.st_size,
                              "mtime_ns": image_stat.st_mtime_ns}
    runtime_bindings["container_identity"] = container_identity
    inode_budget = getattr(args, "setup_inode_budget", None)
    if inode_budget is not None and (type(inode_budget) is not int or inode_budget < 1):
        raise ValueError("setup-inode-budget must be a positive integer based on setup/output evidence")
    rollout_interval = getattr(args, "rollout_save_interval", None)
    if (single_allocation or final_only) and (site != "hangang" or family != "apertus8b"):
        raise ValueError("single-allocation/final-only options are supported only for HANGANG Apertus")
    if eager_vllm and (site != "hangang" or family != "apertus8b"):
        raise ValueError("eager vLLM is currently supported only for HANGANG Apertus")
    if reusable_gym_environment and site != "hangang":
        raise ValueError("reusable Gym environments require HANGANG")
    if shared_dataset_cache and site != "hangang":
        raise ValueError("shared dataset cache is supported only on HANGANG")
    if rollout_interval is not None and (site != "hangang" or type(rollout_interval) is not int or rollout_interval < 0):
        raise ValueError("rollout-save-interval must be non-negative and requires HANGANG")
    if final_only and not single_allocation:
        raise ValueError("final-checkpoint-only requires single-allocation")
    if final_only and phase_order != ("single", "multi"):
        raise ValueError("final-checkpoint-only requires the ordered phases single multi")
    if final_only and checkpointing.get("ft_save_period") is not None:
        raise ValueError("final-checkpoint-only requires a recipe without periodic FT saves")
    execution_phase = None
    if ordered_curriculum:
        # Concatenate complete phase batches, preserving the original drop-last
        # boundary without writing an intermediate single-phase checkpoint.
        execution_phase = {"name": "curriculum", "rows": sum(p["trained_rows"] for p in phases),
                           "trained_rows": sum(p["trained_rows"] for p in phases), "dropped_rows": 0,
                           "minimum_steps": cumulative, "start_step": 0, "target_step": cumulative,
                           "validation_rows": sum(p["validation_rows"] for p in phases),
                           "effective_validation_rows": validation_file_rows or
                               sum(p["effective_validation_rows"] for p in phases),
                           "test_rows": sum(p["test_rows"] for p in phases),
                           "train": str(run_dir / "datasets/curriculum/train.jsonl"),
                           "validation": str(run_dir / "datasets/curriculum/validation.jsonl"),
                           "checkpoint_dir": str(((saved_plan or {}).get("execution_phase") or {}).get("checkpoint_dir")
                                                 or checkpoints_root / ("final" if final_only else "curriculum")),
                           "initial_resume_source": "base model"}
    return {"version": 3, "site": site, "model": args.model, "mode": args.mode, "dataset": args.dataset,
            "model_path": str(model_path),
            "validation_file": str(validation_file) if validation_file else None,
            "validation_file_rows": validation_file_rows,
            "validation_rows": (validation_file_rows if validation_file_rows is not None else
                                sum(phase["validation_rows"] for phase in phases)),
            "validation_file_sha256": (
                hashlib.sha256(validation_file.read_bytes()).hexdigest() if validation_file else None
            ),
            "training_config_sha256": training_config_sha256,
            "prepared_checkout": str(checkout), "runtime_bindings": runtime_bindings,
            "script": str(HERE / "training.py"),
            "dataset_root": str(args.dataset_root.resolve()), "inventory": counts,
            "run_id": args.run_id, "run_dir": str(run_dir), "recipe": str(HERE / recipe),
            "checkpoint_root": str(checkpoints_root),
            "archive_root": archive_root,
            "transfer_script": str(TRANSFER / ("transfer-kisti.sh" if site == "hangang" else "transfer.sh")),
            "nodes": nodes, "gpus_per_node": gpus_per_node, "partition": args.partition, "account": args.account,
            "generation_nodes": config_value(recipe_data, "policy", "generation", "colocated", "resources", "num_nodes"),
            "qos": getattr(args, "qos", None),
            "limits": limits, "job_seconds": seconds, "job_time": clock(seconds),
            "save_margin_seconds": 1200, "checkpoint_deadline": clock(seconds - 1200, nemo=True),
            "checkpoint_save_period": None if final_only else save_period,
            "validation_period": validation_period,
            "async_mode": async_mode, "scheduler_enabled": scheduler_enabled,
            "single_allocation": single_allocation,
            "rollout_save_interval": rollout_interval,
            "eager_vllm": eager_vllm,
            "reusable_gym_environment": reusable_gym_environment,
            "shared_dataset_cache": shared_dataset_cache,
            "dataset_cache": None,
            "archive_requires_approval": site == "hangang",
            "allow_unarchived": bool(getattr(args, "allow_unarchived", False)),
            "final_checkpoint_only": final_only, "ordered_curriculum": ordered_curriculum,
            "execution_phase": execution_phase,
            "setup_inode_budget": inode_budget,
            "checkpoint_retention_scope": "run" if ordered_curriculum and not final_only else "phase",
            "checkpoint_keep_latest": 1 if final_only else 2 if ordered_curriculum else None,
            "checkpoint_write_slots": 1 if final_only else 3 if ordered_curriculum else None,
            "checkpoint_keep_top_k": 0 if ordered_curriculum and not final_only else keep_top_k,
            "checkpoint_ft_save_period": (None if final_only else 5 if ordered_curriculum
                                          else checkpointing.get("ft_save_period")),
            "checkpoint_ft_keep_latest_k": (None if final_only else 2 if ordered_curriculum
                                            else checkpointing.get("ft_keep_latest_k")),
            "checkpoint_retention": ("one final allocation checkpoint; no periodic saves" if final_only else
                                     "latest two finalized full-state checkpoints across the run; "
                                     "keep two completed checkpoints plus a temporary third during each save" if ordered_curriculum else
                                     "all intermediate and final checkpoints" if keep_top_k is None else f"top {keep_top_k}"),
            "scheduler_horizon": scheduler_horizon,
            "max_total_sequence_length": max_total_sequence_length, "max_new_tokens": max_new_tokens,
            "packing_budgets": packing_budgets,
            "batch_size": batch, "num_generations_per_prompt": generations,
            "rollout_sequences_per_step": rollout_batch, "train_global_batch_size": train_global_batch,
            "drop_last": True, "shuffle": shuffle,
            "phase_order": list(phase_order), "phases": phases,
            "wandb_project": os.environ.get("WANDB_PROJECT", "if-gym"),
            "wandb_entity": os.environ.get("WANDB_ENTITY", "nutemmax-epfl"),
            "run_names": f"{args.run_id}-<phase>-j<segment:04d>",
            "dependencies": ("save at deadline; explicit resume required; no automatic resubmission on HANGANG"
                             if site == "hangang" else
                             "run phases in this allocation; stop at deadline without submitting continuations"
                             if single_allocation else
                             "submit next segment only after finalized checkpoint; DEPENDENCY=afterok:<current_job_id>; failure stops chain"),
            "blockers": blockers}


def launch(plan: dict) -> None:
    import fcntl
    from training import checkpoint_info, latest_checkpoint, phase_overrides, phase_runtime_context, select_phase
    run_dir = Path(plan["run_dir"])
    with (run_dir / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        phase, previous = select_phase(plan)
        if phase is None:
            print(f"Curriculum already complete: {run_dir}")
            return
        attempts = run_dir / "submissions"
        attempts.mkdir(exist_ok=True)
        attempt = len(list(attempts.glob("initial-*.json"))) + 1
        launch_name = f"{plan['run_id']}-{phase['name']}-launch{attempt:04d}"
        bindings = dict(plan.get("runtime_bindings") or {})
        scratch = bindings.get("scratch", os.environ.get("SCRATCH", f"/iopsstor/scratch/cscs/{os.environ.get('USER', 'unknown')}"))
        checkout = bindings.get("prepared_checkout", plan.get("prepared_checkout"))
        bindings.setdefault("ifgym_root", str(ROOT))
        bindings["prepared_checkout"] = checkout
        bindings.setdefault("projects_dir", os.environ.get("IFGYM_PROJECTS_DIR", str(Path(scratch) / "ifgym-nemo-rl")))
        bindings.setdefault("nemo_rl_dir", checkout)
        bindings.setdefault("edf_name", f"nemo-rl-ifgym-{'apertus8b' if plan['model'] == 'apertus8b' else 'chonk'}-rollouts")
        bindings.setdefault("wandb_key_file", os.environ.get("WANDB_KEY_FILE", str(Path.home() / ".wandb_api_key")))
        bindings["scratch"] = scratch
        bindings["gym_venv_dir"] = bindings.get("gym_venv_dir") or str(
            Path(scratch) / "nemo-rl-apertus2" / "ifgym-venvs" / launch_name
        )
        if not bindings.get("prepared_checkout") or not bindings.get("nemo_rl_dir"):
            raise ValueError("plan is missing the prepared NeMo-RL checkout; refusing a generic setup")
        plan["runtime_bindings"] = bindings
        atomic_json(run_dir / "plan.json", plan)
        if plan.get("shared_dataset_cache"):
            print(f"Using shared IFGym dataset cache version {plan['dataset_cache']['version_id']}", flush=True)
        job_file = attempts / f"initial-{attempt:04d}-job-id"
        atomic_json(attempts / f"initial-{attempt:04d}.json", {"name": launch_name})
        env = os.environ.copy()
        current = latest_checkpoint(Path(phase["checkpoint_dir"]))
        if (plan.get("checkpoint_retention_scope") == "run" and current is None
                and any((run_dir / "segments").glob("*.json"))):
            raise ValueError("Prior training segments exist but no recovery checkpoint remains; "
                             "refusing to silently restart this run from base weights")
        before_step = int(checkpoint_info(current)["total_steps"]) if current else 0
        start_step = int(previous["total_steps"]) if previous else 0
        runtime_context = phase_runtime_context(plan, phase, start_step, before_step)
        env.update(EXPERT_DIR=str(INFRA / "experts/instruction-following"), OUT=str(run_dir), PARTITION=plan["partition"], ACCOUNT=plan["account"], QOS=plan.get("qos") or "",
                   SITE=plan.get("site", "alps"), JOB_TIME=plan["job_time"], RUN=launch_name, RECIPE=plan["recipe"],
                   WANDB_PROJECT=plan["wandb_project"], WANDB_ENTITY=plan["wandb_entity"],
                   IFGYM_ROOT=bindings["ifgym_root"], IFGYM_PREPARED_CHECKOUT="1",
                   IFGYM_PROJECTS_DIR=bindings["projects_dir"], IFGYM_NEMO_RL_DIR=bindings["nemo_rl_dir"],
                   IFGYM_EDF_NAME=bindings["edf_name"], IFGYM_UV_VENV_DIR=bindings["gym_venv_dir"],
                   IFGYM_UV_LINK_MODE=bindings["uv_link_mode"],
                   PROJECTS_DIR=bindings["projects_dir"], NEMO_RL_DIR=bindings["nemo_rl_dir"],
                   EDF_NAME=bindings["edf_name"], WANDB_KEY_FILE=bindings["wandb_key_file"],
                   SCRATCH=scratch,
                   IFGYM_TRAIN_FILE=phase["train"], IFGYM_VALIDATION_FILE=phase["validation"],
                   IFGYM_TRAIN_SCRIPT=str(HERE / "training.py"), JOB_ID_FILE=str(job_file),
                   IFGYM_APERTUS_MODEL_DIR=plan["model_path"] if plan["model"] == "apertus8b" else "",
                   IFGYM_CHONK_MODEL_DIR=plan["model_path"] if plan["model"] != "apertus8b" else "",
                   IFGYM_PHASE_MAX_STEPS=str(runtime_context["max_num_steps"]),
                   IFGYM_PHASE_MAX_EPOCHS=str(runtime_context["max_num_epochs"]),
                   IFGYM_SCHEDULER_HORIZON=str(runtime_context["scheduler_horizon"]),
                   DRIVER_RETRIES="0")
        env.update(IFGYM_PLAN_FILE=str(run_dir / "plan.json"), IFGYM_PLAN_PYTHON=sys.executable,
                   IFGYM_DEFER_DATASET_CACHE_VALIDATION=("1" if plan.get("shared_dataset_cache") else "0"))
        if plan.get("site") == "hangang":
            env["IFGYM_CHECKPOINT_DIR"] = str(phase["checkpoint_dir"])
        else:
            env["JOB_UV_CACHE_DIR"] = str(run_dir / "uv-cache")
            env["IFGYM_PYDEPS"] = str(Path(bindings["nemo_rl_dir"]).parent / "pydeps")
        # The manifest path is an explicit CLI override so it survives Slurm/Ray environments.
        command = ["bash", str(HERE / "run.sh"), plan["model"],
                   f"++ifgym_manifest={run_dir / 'plan.json'}",
                   f"checkpointing.checkpoint_must_save_by={plan['checkpoint_deadline']}"]
        command.extend(phase_overrides(plan, phase, int(previous["total_steps"]) if previous else 0,
                                       launch_name, before_step))
        with (run_dir / "submission.log").open("a") as log:
            subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        job_id = job_file.read_text().strip()
        if not job_id.isdigit():
            raise RuntimeError("launcher did not return a numeric job ID")
        print(f"Submitted {launch_name}, job {job_id}; outputs: {run_dir}")


def require_inactive_jobs(job_ids: list[str]) -> None:
    # squeue -j returns an error for completed IDs after they leave the live queue.
    result = subprocess.run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%A"],
                            capture_output=True, text=True, check=True, timeout=8)
    if set(result.stdout.split()) & set(job_ids):
        raise ValueError("run still has active or pending Slurm jobs; refusing duplicate submission")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--mode", choices=("debug", "full"), required=True)
    parser.add_argument("--dataset", choices=("debug", "full"), help="Independent of partition/run mode; defaults to mode")
    parser.add_argument("--phases", nargs="+", choices=PHASES, default=list(PHASES),
                        help="Training phases and order; multi interleaves random and correlated (default: single multi)")
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--validation-file", type=Path,
                        help="Use this isolated JSONL file for validation in every training phase")
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--checkpoint-root", type=Path,
                        help="Clariden checkpoint directory for this run; saved resume paths take precedence")
    parser.add_argument("--run-id", required=True, help="Unique, stable ID; reuse with --resume after a failed segment")
    parser.add_argument("--site", choices=("alps", "cscs", "hangang"), default=_site())
    parser.add_argument("--partition", help="Slurm partition; defaults to the selected site profile")
    parser.add_argument("--account", help="Slurm account; defaults to the selected site profile")
    parser.add_argument("--qos", help="Slurm job QoS, separate from --partition")
    parser.add_argument("--job-time", help="Finite Slurm duration request (for example 12:00:00)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cached-limits", action="store_true", help="Dry-run only: use cached site documentation")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--single-allocation", action="store_true",
                        help="HANGANG Apertus: execute both phases within one allocation; never auto-resubmit")
    parser.add_argument("--rollout-save-interval", type=int,
                        help="HANGANG: save detailed rollout payloads every N steps; zero disables them")
    parser.add_argument("--final-checkpoint-only", action="store_true",
                        help="HANGANG Apertus: ordered curriculum, no intermediate or periodic checkpoint")
    parser.add_argument("--eager-vllm", action="store_true",
                        help="HANGANG Apertus: disable vLLM torch.compile cache generation")
    parser.add_argument("--reusable-gym-environment", action="store_true",
                        help="HANGANG: reuse a validated, fingerprinted Gym venv on scratch")
    parser.add_argument("--shared-dataset-cache", action="store_true",
                        help="HANGANG: reuse immutable, validated wrapped train/validation datasets")
    parser.add_argument("--allow-unarchived", action="store_true",
                        help="Retain outputs on scratch when the archive cannot fit; never delete them")
    parser.add_argument("--setup-inode-budget", type=int,
                        help="Audited new scratch file-slot allowance for setup and outputs; no assumed default")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", args.run_id):
        parser.error("run-id must contain only letters, digits, underscores or hyphens, max 101 characters")
    if args.cached_limits and not args.dry_run:
        parser.error("--cached-limits is allowed only with --dry-run")
    if len(set(args.phases)) != len(args.phases):
        parser.error("--phases cannot contain duplicates")
    args.dataset = args.dataset or args.mode
    args.site = "alps" if args.site == "cscs" else args.site
    os.environ["SITE"] = args.site
    hangang = args.site == "hangang"
    args.output_root = args.output_root or default_output_root()
    args.partition = args.partition or os.environ.get("RUN_PARTITION" if args.mode == "full" else "DEFAULT_PARTITION") or (
        ("intTest" if hangang else "debug") if args.mode == "debug" else ("intTest" if hangang else "preemptable"))
    args.account = args.account or os.environ.get("ACCOUNT") or ("in0138" if hangang else "infra01")
    try:
        args.requested_job_seconds = (_job_seconds(args.job_time) if args.job_time else
                                      (90 * 60 if hangang and args.mode == "debug" else
                                       12 * 3600 if hangang else None))
    except ValueError as exc:
        parser.error(str(exc))
    scratch = _scratch_root()
    data_root = (scratch / "datasets/ifgym" if hangang else
                 Path(os.environ.get("IFGYM_DATA_ROOT", str(STORE_DATASETS))))
    args.dataset_root = args.dataset_root or data_root / "outputs" / ("rl-debug" if args.dataset == "debug" else "rl-v1")
    for path in (args.output_root, args.dataset_root, args.checkpoint_root):
        if path is None:
            continue
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", str(path.resolve())):
            parser.error("dataset/output/checkpoint paths must use letters, digits, underscores, dots, slashes or hyphens")
    if args.dataset_root.resolve() in (args.output_root.resolve() / args.run_id).parents:
        parser.error("run outputs must be outside the raw generated dataset root")
    saved_resume_plan = None
    if args.resume:
        saved_path = args.output_root / args.run_id / "plan.json"
        if not saved_path.is_file():
            parser.error(f"resume plan does not exist: {saved_path}")
        if saved_path.is_file():
            saved_resume_plan = json.loads(saved_path.read_text())
            args.model = saved_resume_plan["model"]
            if args.model not in MODELS:
                parser.error(f"saved model is unsupported: {args.model}")
            args.dataset = saved_resume_plan.get("dataset", args.dataset)
            args.dataset_root = Path(saved_resume_plan["dataset_root"])
            args.final_checkpoint_only = bool(saved_resume_plan.get("final_checkpoint_only"))
            args.single_allocation = bool(saved_resume_plan.get("single_allocation"))
            args.ordered_curriculum = bool(saved_resume_plan.get(
                "ordered_curriculum", saved_resume_plan.get("execution_phase") is not None))
            # A wrapper's new default must not redirect an existing run's paths.
            args.shared_dataset_cache = bool(saved_resume_plan.get(
                "shared_dataset_cache", saved_resume_plan.get("dataset_cache") is not None))
            args.reusable_gym_environment = bool(saved_resume_plan.get("reusable_gym_environment"))
            args.eager_vllm = bool(saved_resume_plan.get("eager_vllm"))
            args.rollout_save_interval = saved_resume_plan.get("rollout_save_interval")
            args.setup_inode_budget = saved_resume_plan.get("setup_inode_budget")
    limits = query_limits(args.partition, 1, account=args.account, cached=args.cached_limits, site=args.site, qos=args.qos)
    counts = planning_inventory(args.dataset_root, shared_dataset_cache=args.shared_dataset_cache)
    plan = make_plan(args, counts, limits, saved_plan=saved_resume_plan)
    if saved_resume_plan is not None:
        plan["archive_root"] = saved_resume_plan.get("archive_root", plan["archive_root"])
        validate_recovery_resume(saved_resume_plan, plan)
    if plan["site"] == "hangang":
        if args.cached_limits:
            plan["blockers"].append("live storage preflight is required before submission")
        else:
            plan["storage"] = check_hangang_storage(plan)
    if plan["shared_dataset_cache"]:
        if saved_resume_plan is not None:
            saved_cache = saved_resume_plan.get("dataset_cache")
            if not isinstance(saved_cache, dict):
                raise ValueError("saved shared-dataset-cache plan has no immutable cache specification")
            restore_dataset_cache_paths(plan, saved_cache)
        else:
            configure_shared_dataset_cache(plan)
        plan["wrapped_inventory"] = {}
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return
    require_scratch_run(Path(plan["run_dir"]))
    if plan["blockers"]:
        raise ValueError("; ".join(plan["blockers"]))
    if not (Path(plan["model_path"]) / "config.json").is_file():
        raise ValueError(
            f"model is not staged at {plan['model_path']}; stage the model before creating a training run"
        )
    run_dir = Path(plan["run_dir"])
    if args.resume:
        saved = saved_resume_plan or json.loads((run_dir / "plan.json").read_text())
        legacy = int(saved.get("version", 1)) < 2
        stable_keys = ("model", "mode", "dataset_root", "inventory", "partition", "qos") if legacy else (
            "model", "mode", "dataset_root", "inventory", "batch_size", "partition", "qos",
            "shared_dataset_cache")
        for key in stable_keys:
            if saved.get(key, False if key == "shared_dataset_cache" else None) != plan[key]:
                raise ValueError(f"resume configuration changed: {key}")
        if plan["shared_dataset_cache"]:
            saved_version = (saved.get("dataset_cache") or {}).get("version_id")
            requested_version = (plan.get("dataset_cache") or {}).get("version_id")
            if not saved_version or saved_version != requested_version:
                raise ValueError("resume configuration changed: dataset_cache.version_id")
        if bool(saved.get("final_checkpoint_only")) != bool(plan.get("final_checkpoint_only")):
            raise ValueError("resume configuration changed: final_checkpoint_only")
        saved_order = saved.get("phase_order", [phase["name"] for phase in saved["phases"]])
        requested_order = plan["phase_order"]
        if plan.get("ordered_curriculum") and saved_order != requested_order:
            raise ValueError("resume configuration changed: ordered curriculum phase order")
        completed = run_dir / "completed"
        is_appending = validate_resume_order(saved_order, requested_order, completed)
        job_ids = []
        for receipt in (run_dir / "submissions").glob("*.json"):
            job_id = json.loads(receipt.read_text()).get("job_id")
            if job_id:
                job_ids.append(str(job_id))
        for receipt in (run_dir / "submissions").glob("*-job-id"):
            job_ids.append(receipt.read_text().strip())
        if job_ids:
            require_inactive_jobs(job_ids)
        if is_appending:
            for phase in plan["phases"]:
                if phase["name"] in saved_order:
                    continue
                for split in ("train", "validation"):
                    path = Path(phase[split])
                    if not path.is_file() or path.stat().st_size == 0:
                        raise ValueError(f"missing wrapped data for appended phase {phase['name']}: {path}")
        completion = run_dir / "complete.json"
        if completion.exists() and saved_order == requested_order:
            print(f"Curriculum already complete: {completion}")
            return
        if completion.exists():
            archive = completed / "complete-before-extension.json"
            suffix = 1
            while archive.exists():
                archive = completed / f"complete-before-extension-{suffix}.json"
                suffix += 1
            os.replace(completion, archive)
        if legacy:
            # Keep the frozen training values in version-1 manifests; queued jobs may still
            # be using staged recipe snapshots that differ from current YAML.
            for key in ("limits", "job_seconds", "job_time", "checkpoint_deadline"):
                saved[key] = plan[key]
        else:
            saved.update(plan)
        plan = saved
        atomic_json(run_dir / "plan.json", plan)
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        if plan["shared_dataset_cache"]:
            atomic_json(run_dir / "plan.json", plan)
            launch(plan)
            return
        outputs = adapter().prepare_generated_root(args.dataset_root, run_dir / "datasets")
        plan["wrapped_inventory"] = {}
        for (phase, split), (path, count) in outputs.items():
            if count != plan["inventory"][phase][split]["rows"]:
                raise ValueError(f"source count changed during conversion: {phase}/{split}")
            stat = path.stat()
            plan["wrapped_inventory"][str(path)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        merged_inventory = {}
        for split in ("train", "validation"):
            random_path = outputs[("random", "train" if split == "train" else "val")][0]
            correlated_path = outputs[("correlated", "train" if split == "train" else "val")][0]
            merged_path = run_dir / "datasets" / "multi" / f"{split}.jsonl"
            expected_rows = (plan["inventory"]["random"]["train" if split == "train" else "val"]["rows"]
                             + plan["inventory"]["correlated"]["train" if split == "train" else "val"]["rows"])
            actual_rows = merge_interleaved_jsonl((random_path, correlated_path), merged_path)
            if actual_rows != expected_rows:
                raise ValueError(f"merged row count changed for multi/{split}: {actual_rows} != {expected_rows}")
            stat = merged_path.stat()
            plan["wrapped_inventory"][str(merged_path)] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            merged_inventory[split] = actual_rows
        planned_multi = next((p["rows"] for p in plan["phases"] if p["name"] == "multi"), None)
        if planned_multi is not None and merged_inventory["train"] != planned_multi:
            raise ValueError("merged multi training rows do not match the phase plan")
        prepare_ordered_curriculum(plan)
        atomic_json(run_dir / "plan.json", plan)
    launch(plan)


if __name__ == "__main__":
    main()
