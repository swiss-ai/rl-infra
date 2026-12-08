#!/usr/bin/env python3
"""Run IFGym phases, with a bounded single-allocation mode for HANGANG."""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import runpy
import re
import shutil
import subprocess
import sys
import tempfile
import time

from workflow import HERE, INFRA, TRANSFER, atomic_json, require_scratch_run, add_archived_kisti_support

# This driver lives outside the prepared checkout mounted by the EDF.
sys.path.insert(0, "/opt/nemo-rl")


def latest_checkpoint(directory: Path) -> Path | None:
    checkpoints = [p for p in directory.glob("step_*") if p.name[5:].isdigit() and p.is_dir()]
    return max(checkpoints, key=lambda p: int(p.name[5:]), default=None)


def plan_async_mode(plan: dict) -> bool:
    return bool(plan.get("async_mode", plan["model"] != "apertus8b"))


def phase_runtime_context(plan: dict, phase: dict, start_step: int, before_step: int = 0) -> dict[str, int]:
    async_mode = plan_async_mode(plan)
    target = start_step + phase["minimum_steps"]
    if async_mode:
        target = max(target, before_step + 1)
    scheduler_horizon = max(
        plan["phases"][-1]["target_step"],
        start_step + phase["minimum_steps"],
        before_step + 1 if async_mode else 0,
    )
    return {
        "max_num_steps": target,
        "max_num_epochs": target if async_mode else 1,
        "scheduler_horizon": scheduler_horizon,
    }


def checkpoint_info(checkpoint: Path) -> dict:
    return json.loads((checkpoint / "training_info.json").read_text())


def select_phase(plan: dict) -> tuple[dict | None, dict | None]:
    previous = None
    for phase in ([plan["execution_phase"]] if plan.get("execution_phase") else plan["phases"]):
        marker = Path(plan["run_dir"]) / "completed" / f"{phase['name']}.json"
        if not marker.exists():
            return phase, previous
        previous = json.loads(marker.read_text())
        checkpoint_info(Path(previous["checkpoint"]))
    return None, previous


def seed_phase(previous: Path, destination: Path, *, async_mode: bool) -> Path:
    """Keep policy/optimizer/scheduler intact; start the next phase's stream at zero."""
    import torch
    import yaml
    import nemo_rl.algorithms.grpo as grpo

    info = checkpoint_info(previous)
    step = int(info["total_steps"])
    target = destination / f"step_{step}"
    destination.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".phase-seed-", dir=destination))
    try:
        (temporary / "policy").symlink_to((previous / "policy").resolve(), target_is_directory=True)
        info.update(current_step=step if async_mode else 0, current_epoch=0)
        atomic_json(temporary / "training_info.json", info)
        shutil.copy2(previous / "train_dataloader.pt", temporary / "train_dataloader.pt")
        saved_config = yaml.safe_load((previous / "config.yaml").read_text())
        # The pinned loader's dataset-swap guard compares dataset_name, not path.
        saved_config["data"]["train"] = {"dataset_name": "ifgym_previous_phase"}
        (temporary / "config.yaml").write_text(yaml.safe_dump(saved_config))
        if async_mode:
            torch.save({grpo.FRONTIER_ORDINAL_KEY: 0, grpo.RESUME_BASE_ORDINAL_KEY: 0,
                        grpo.TRAINED_TASK_INDICES_KEY: [], grpo.NEXT_NEMO_GYM_TASK_INDEX_KEY: 0},
                       temporary / "rollouts.pt")
        os.replace(temporary, target)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target


def allocation_deadline(plan: dict) -> int:
    value = os.environ.get("SLURM_JOB_END_TIME")
    if value and value.isdigit():
        return int(value) - plan["save_margin_seconds"]
    start = os.environ.get("SLURM_JOB_START_TIME")
    if start and start.isdigit():
        return int(start) + plan["job_seconds"] - plan["save_margin_seconds"]
    raise RuntimeError("SLURM_JOB_END_TIME or SLURM_JOB_START_TIME is required; refusing a timeout measured after model loading")


def allocation_context(plan: dict) -> tuple[str, int]:
    """Read the allocation context captured before the EDF filters Slurm variables."""
    job_id = os.environ.get("SLURM_JOB_ID", "")
    if job_id.isdigit():
        try:
            return job_id, allocation_deadline(plan)
        except RuntimeError:
            pass
    log = Path(os.readlink("/proc/self/fd/1")).resolve()
    expected_parent = (Path(plan["run_dir"]) / "slurm").resolve()
    if log.name != "ray-driver.log" or log.parent.parent != expected_parent:
        raise RuntimeError("cannot locate this run's allocated Ray driver log")
    context = json.loads((log.parent / "slurm-context.json").read_text())
    job_id = str(context["job_id"])
    end_time = context["end_time"]
    if (not job_id.isdigit() or not re.fullmatch(rf"{job_id}(?:-\d+)?-logs", log.parent.name)
            or type(end_time) is not int or end_time <= 0):
        raise ValueError("invalid allocation context; refusing a timeout measured after model loading")
    return job_id, end_time - plan["save_margin_seconds"]


def configure_allocated_kisti_runtime(plan: dict, job_id: str, *, record: bool = False) -> dict[str, str]:
    """Apply narrowly scoped KISTI job env after validating captured allocation context."""
    if plan.get("site") != "hangang":
        return {}
    if (not job_id.isdigit() or type(plan.get("nodes")) is not int or plan["nodes"] < 1
            or type(plan.get("gpus_per_node")) is not int or plan["gpus_per_node"] < 1):
        raise ValueError("KISTI runtime settings require a validated GPU allocation")
    add_archived_kisti_support()
    from kisti_nccl import configure_single_node_nccl
    nccl_env = configure_single_node_nccl(plan)
    os.environ.update(nccl_env)
    if record and nccl_env:
        bindings = plan.setdefault("runtime_bindings", {})
        bindings["nccl_env"] = dict(nccl_env)
        print("KISTI NCCL transport configured: NCCL_NET=Socket, NCCL_NET_PLUGIN=none", flush=True)
    if plan.get("shared_dataset_cache"):
        os.environ["IFGYM_KISTI_GPU_JOB"] = "1"
    return nccl_env


def prepare_shared_dataset_cache(plan: dict, manifest: Path, job_id: str) -> None:
    """Validate or build shared train/validation artifacts inside the allocated job."""
    if not plan.get("shared_dataset_cache"):
        return
    if (plan.get("site") != "hangang" or plan.get("model") not in {"apertus8b", "chonk-v3", "chonk-v3-14n"}
            or type(plan.get("nodes")) is not int or plan["nodes"] < 1
            or type(plan.get("gpus_per_node")) is not int or plan["gpus_per_node"] < 1
            or os.environ.get("IFGYM_KISTI_GPU_JOB") != "1" or not job_id.isdigit()):
        raise RuntimeError("shared dataset cache may only be prepared inside a validated KISTI GPU job")
    add_archived_kisti_support()
    from kisti_datasets import ensure_prepared_dataset_cache
    wrapped_inventory = ensure_prepared_dataset_cache(plan)
    if not isinstance(wrapped_inventory, dict):
        raise ValueError("shared dataset cache returned an invalid wrapped inventory")
    plan["wrapped_inventory"] = wrapped_inventory
    atomic_json(manifest, plan)


def phase_overrides(plan: dict, phase: dict, start_step: int, job_name: str, before_step: int = 0) -> list[str]:
    legacy = int(plan.get("version", 1)) < 2
    context = phase_runtime_context(plan, phase, start_step, before_step)
    run_dir = Path(plan["run_dir"])
    validation_path = plan.get("validation_file") or phase["validation"]
    overrides = [f"data.train.data_path={phase['train']}", f"data.validation.data_path={validation_path}",
            f"policy.model_name={plan['model_path']}",
            f"checkpointing.checkpoint_dir={phase['checkpoint_dir']}",
            f"logger.log_dir={run_dir / 'logs' / job_name}",
            f"env.rollout_dir={run_dir / 'rollouts' / job_name}",
            f"++env.nemo_gym.nemo_gym_log_dir={run_dir / 'gym-logs' / job_name}",
            f"logger.wandb.project={plan['wandb_project']}",
            f"++logger.wandb.entity={plan['wandb_entity']}",
            f"logger.wandb.name={plan['run_id']}", f"++logger.wandb.id={plan['run_id']}",
            "++logger.wandb.resume=allow"]
    if plan.get("generation_nodes") is not None:
        overrides.append(f"policy.generation.colocated.resources.num_nodes={plan['generation_nodes']}")
    if plan.get("site") == "hangang" and plan.get("model", "").startswith("chonk"):
        overrides.append('++policy.megatron_cfg.env_vars.PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"')
    if plan.get("eager_vllm"):
        overrides.append("policy.generation.vllm_cfg.enforce_eager=true")
    if plan.get("final_checkpoint_only"):
        # The pinned trainer always saves at final step or allocation deadline.
        # Use a positive unreachable period: zero would cause modulo-by-zero.
        overrides.extend(["checkpointing.save_period=2147483647", "checkpointing.keep_top_k=1"])
    elif plan.get("checkpoint_retention_scope") == "run":
        overrides.extend(["checkpointing.enabled=true", "checkpointing.save_optimizer=true",
                          "checkpointing.keep_top_k=0", "++checkpointing.ft_keep_latest_k=2",
                          "++checkpointing.ft_save_period=5", "checkpointing.metric_name=null"])
    if plan.get("rollout_save_interval") == 0:
        overrides.append("++logger.wandb.log_nemo_gym_full_result_tables=false")
    if legacy:
        overrides.extend([
            "data.train.dataset_name=NemoGymDataset", "data.validation.dataset_name=NemoGymDataset",
            "data.shuffle=false", "data.num_workers=0", "data.max_input_seq_length=null",
            f"grpo.num_prompts_per_step={plan['batch_size']}",
            f"grpo.val_period={plan.get('validation_period', 20)}",
            f"grpo.max_num_epochs={context['max_num_epochs']}",
            f"grpo.max_num_steps={context['max_num_steps']}",
            "checkpointing.enabled=true", "checkpointing.save_optimizer=true", "checkpointing.metric_name=null",
            f"checkpointing.keep_top_k={'null' if plan['mode'] == 'full' else '1'}",
            "logger.wandb_enabled=true", "++env.should_log_nemo_gym_responses=false",
            "++logger.wandb.log_nemo_gym_full_result_tables=true",
        ])
        if plan["model"] == "apertus8b":
            overrides.extend([
                "policy.sequence_packing.enabled=false",
                "++policy.dtensor_cfg.automodel_kwargs.attn_implementation=sdpa",
            ])
        if plan["mode"] == "debug":
            backend = "dtensor_cfg" if plan["model"] == "apertus8b" else "megatron_cfg"
            overrides.extend([
                f"++policy.{backend}.env_vars.CUDA_LAUNCH_BLOCKING='1'",
                f"++policy.{backend}.env_vars.TORCH_SHOW_CPP_STACKTRACES='1'",
            ])
    return overrides


def prepare_reusable_environment_overrides(plan: dict, config_path: str | Path,
                                          manifest: Path, job_id: str) -> list[str]:
    """Prepare the validated shared Gym environment inside its allocated job."""
    if not plan.get("reusable_gym_environment"):
        return []
    if (plan.get("site") != "hangang" or plan.get("model") not in ("apertus8b", "chonk-v3", "chonk-v3-14n")
            or type(plan.get("nodes")) is not int or plan["nodes"] < 1
            or type(plan.get("gpus_per_node")) is not int or plan["gpus_per_node"] < 1
            or not job_id.isdigit()):
        raise ValueError("reusable Gym environment requires a validated HANGANG Apertus or Chonk GPU allocation")
    # EDF may filter Slurm variables, so only authorize the helper after
    # allocation_context has validated the captured job ID and deadline.
    os.environ["IFGYM_KISTI_GPU_JOB"] = "1"
    add_archived_kisti_support()
    from kisti_environment import prepare_reusable_gym_environment
    reusable_root = prepare_reusable_gym_environment(plan, config_path)
    bindings = plan.setdefault("runtime_bindings", {})
    bindings["gym_venv_dir"] = str(reusable_root)
    atomic_json(manifest, plan)
    return [
        f"++env.nemo_gym.uv_venv_dir={reusable_root}",
        "++env.nemo_gym.skip_venv_if_present=true",
    ]


def replace_phase_overrides(arguments: list[str], overrides: list[str]) -> list[str]:
    """Replace inherited launch-phase values before starting a different phase."""
    keys = {value.lstrip("+").split("=", 1)[0] for value in overrides}
    return [value for value in arguments
            if not value.startswith("++ifgym_manifest=")
            and value.lstrip("+").split("=", 1)[0] not in keys] + overrides


def continuation_runtime_bindings(plan: dict, checkpoint: Path | None) -> dict[str, str]:
    """Recover the setup used for this run without consulting launcher defaults."""
    bindings = dict(plan.get("runtime_bindings") or {})
    family = "apertus8b" if plan["model"] == "apertus8b" else "chonk"
    checkout = bindings.get("nemo_rl_dir") or bindings.get("prepared_checkout") or plan.get("prepared_checkout")
    if not checkout:
        raise ValueError("plan has no prepared NeMo-RL checkout; refusing generic continuation setup")
    scratch = bindings.get("scratch") or str(Path(plan["run_dir"]).parents[2])
    ifgym_root = bindings.get("ifgym_root") or str(INFRA.parent)
    projects_dir = bindings.get("projects_dir") or str(Path(scratch) / "ifgym-nemo-rl")
    edf_name = bindings.get("edf_name") or f"nemo-rl-ifgym-{family}-rollouts"
    gym_venv_dir = bindings.get("gym_venv_dir")
    if gym_venv_dir is None and checkpoint is not None:
        import yaml
        config_path = checkpoint / "config.yaml"
        if config_path.is_file():
            config = yaml.safe_load(config_path.read_text()) or {}
            gym_venv_dir = (((config.get("env") or {}).get("nemo_gym") or {}).get("uv_venv_dir"))
    if not gym_venv_dir:
        raise ValueError("cannot recover env.nemo_gym.uv_venv_dir for continuation; refusing launcher default")
    wandb_key_file = bindings.get("wandb_key_file") or os.environ.get("WANDB_KEY_FILE")
    if not wandb_key_file:
        home = os.environ.get("HOME", "")
        user = os.environ.get("USER", "")
        if home.startswith("/users/"):
            wandb_key_file = str(Path(home) / ".wandb_api_key")
        elif user:
            wandb_key_file = f"/users/{user}/.wandb_api_key"
        else:
            raise ValueError("cannot recover WANDB_KEY_FILE for continuation; refusing container HOME default")
    bindings.update(ifgym_root=str(ifgym_root), prepared_checkout=str(checkout), projects_dir=str(projects_dir),
                    nemo_rl_dir=str(checkout), edf_name=str(edf_name), scratch=str(scratch),
                    gym_venv_dir=str(gym_venv_dir), wandb_key_file=str(wandb_key_file),
                    uv_link_mode=bindings.get(
                        "uv_link_mode",
                        "hardlink" if bindings.get("site") == "hangang" and family == "apertus8b" else "copy",
                    ))
    return bindings


def submit_next(plan: dict, config: str, segment: int, phase_name: str, job_id: str) -> None:
    """Reuse the prepared config/checkout, avoiding setup changes beneath active jobs."""
    receipt = Path(plan["run_dir"]) / "submissions" / f"after-{job_id}.json"
    if receipt.exists():
        print(f"Continuation already recorded for Slurm job {job_id}", flush=True)
        return
    if plan.get("site") == "hangang" or (plan.get("runtime_bindings") or {}).get("site") == "hangang":
        # HANGANG prohibits automatic resubmission. A checkpointed allocation
        # can finish normally, but must not submit its own successor.
        phase, previous = select_phase(plan)
        checkpoint = (latest_checkpoint(Path(phase["checkpoint_dir"])) if phase is not None
                      else Path(previous["checkpoint"]) if previous else None)
        atomic_json(receipt, {
            "status": "manual_resume_required", "source_job_id": job_id,
            "next_phase": phase_name, "checkpoint": str(checkpoint) if checkpoint else None,
            "reason": "HANGANG policy prohibits automatic resubmission",
            "launcher": str(HERE.parents[1] / "archive/kisti/runtime/launch_training.sh"),
            "resume_settings": {"RUN_NAME": plan["run_id"], "WORKFLOW_OPTIONS": ["--resume"]},
        })
        print(f"Checkpoint retained; HANGANG requires an explicit continuation launch. "
              f"Set RUN_NAME={plan['run_id']} and WORKFLOW_OPTIONS=(--resume) in launch_training.sh; "
              f"resume details: {receipt}. No successor job submitted.", flush=True)
        return
    name = f"{plan['run_id']}-{phase_name}-j{segment:04d}"
    log = Path(plan["run_dir"]) / "submissions" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    args = ["bash", str(INFRA / "backends/nemo-rl/launch.sh"), config, str(plan["nodes"]), name,
            f"++ifgym_manifest={Path(plan['run_dir']) / 'plan.json'}",
            f"checkpointing.checkpoint_must_save_by={plan['checkpoint_deadline']}"]
    phase, previous = select_phase(plan)
    current = latest_checkpoint(Path(phase["checkpoint_dir"])) if phase is not None else None
    try:
        bindings = continuation_runtime_bindings(plan, current)
    except (OSError, ValueError) as error:
        detail = str(error)
        log.write_text(detail + "\n")
        atomic_json(log.with_suffix(".failure.json"), {
            "name": name, "command": [], "returncode": None, "stdout": "", "stderr": detail,
        })
        raise
    args.append(f"++env.nemo_gym.uv_venv_dir={bindings['gym_venv_dir']}")
    if phase is not None:
        before_step = int(checkpoint_info(current)["total_steps"]) if current else 0
        start_step = int(previous["total_steps"]) if previous else 0
        runtime_context = phase_runtime_context(plan, phase, start_step, before_step)
        env.update(IFGYM_PHASE_MAX_STEPS=str(runtime_context["max_num_steps"]),
                   IFGYM_PHASE_MAX_EPOCHS=str(runtime_context["max_num_epochs"]),
                   IFGYM_SCHEDULER_HORIZON=str(runtime_context["scheduler_horizon"]))
        args.extend(phase_overrides(plan, phase, start_step, name, before_step))
    env.update(EXPERT_DIR=str(INFRA / "experts/instruction-following"), OUT=plan["run_dir"], PARTITION=plan["partition"], ACCOUNT=plan["account"], QOS=plan.get("qos") or "",
               JOB_TIME=plan["job_time"], DEPENDENCY=f"afterok:{job_id}",
               SCRIPT=str(HERE / "training.py"), DRIVER_RETRIES="0",
               WANDB_PROJECT=plan["wandb_project"], WANDB_ENTITY=plan["wandb_entity"],
               WANDB_KEY_FILE=bindings["wandb_key_file"],
               IFGYM_ROOT=bindings["ifgym_root"], IFGYM_PREPARED_CHECKOUT="1",
               IFGYM_PROJECTS_DIR=bindings["projects_dir"], IFGYM_NEMO_RL_DIR=bindings["nemo_rl_dir"],
               IFGYM_EDF_NAME=bindings["edf_name"], IFGYM_UV_VENV_DIR=bindings["gym_venv_dir"],
               IFGYM_UV_LINK_MODE=bindings["uv_link_mode"],
               PROJECTS_DIR=bindings["projects_dir"], NEMO_RL_DIR=bindings["nemo_rl_dir"],
               EDF_NAME=bindings["edf_name"],
               IFGYM_MAX_TOTAL_SEQUENCE_LENGTH=str(plan["max_total_sequence_length"]),
               IFGYM_APERTUS_MODEL_DIR=plan["model_path"] if plan["model"] == "apertus8b" else "")
    env.update(IFGYM_PLAN_FILE=str(Path(plan["run_dir"]) / "plan.json"),
               IFGYM_PLAN_PYTHON=sys.executable,
               IFGYM_DEFER_DATASET_CACHE_VALIDATION=("1" if plan.get("shared_dataset_cache") else "0"))
    if plan.get("site") == "hangang" and phase is not None:
        env["IFGYM_CHECKPOINT_DIR"] = str(phase["checkpoint_dir"])
    elif plan.get("site") != "hangang":
        env["JOB_UV_CACHE_DIR"] = str(Path(plan["run_dir"]) / "uv-cache")
        env["IFGYM_PYDEPS"] = str(Path(bindings["nemo_rl_dir"]).parent / "pydeps")
    # A continuation must retain the target site's runtime paths from the saved plan.
    if bindings.get("site"):
        env["SITE"] = str(bindings["site"])
    model_dir = bindings.get("chonk_model_dir") or bindings.get("modeldir")
    if model_dir:
        env["IFGYM_CHONK_MODEL_DIR"] = str(model_dir)
    try:
        result = subprocess.run(args, env=env, capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as error:
        stdout = error.stdout or ""
        stderr = error.stderr or ""
        log.write_text(stdout + stderr)
        atomic_json(log.with_suffix(".failure.json"), {
            "name": name, "command": args, "returncode": error.returncode,
            "stdout": stdout, "stderr": stderr,
        })
        raise
    log.write_text(result.stdout + result.stderr)
    matches = re.findall(r"^Submitted batch job ([0-9]+)$", result.stdout, re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError(f"could not identify continuation job; inspect {log}")
    atomic_json(receipt,
                {"job_id": matches[0], "dependency": f"afterok:{job_id}", "name": name})
    print(f"Queued {name}, job {matches[0]}, afterok:{job_id}", flush=True)


def submit_archive(plan: dict, job_id: str) -> None:
    """Queue a separate, retry-safe stage-out without changing training success."""
    run_dir = Path(plan["run_dir"])
    receipt = run_dir / "submissions" / "archive.json"
    if receipt.exists():
        print(f"Archive stage-out already recorded at {receipt}", flush=True)
        return
    archive_root = Path(plan.get("archive_root", "/capstor/store/cscs/swissai/infra01/RL/ifgym/runs"))
    destination = archive_root / plan["run_id"]
    kisti = plan.get("site") == "hangang"
    script = Path(plan.get("transfer_script") if kisti and plan.get("transfer_script")
                  else os.environ.get("IFGYM_TRANSFER_SCRIPT", str(TRANSFER / "transfer.sh")))
    # Saved plans can still point at the helpers' former locations.
    if script in (HERE / "transfer.sh", HERE / "transfer-kisti.sh"):
        script = TRANSFER / script.name
    command = [str(script), "stage-out", str(run_dir), str(destination), "--dependency", f"afterok:{job_id}"]
    submit_env = None
    if kisti:
        command.extend(["--account", str(plan["account"])])
        submit_env = os.environ.copy()
        scratch = (plan.get("runtime_bindings") or {}).get("scratch")
        if scratch:
            submit_env["IFGYM_SCRATCH_ROOT"] = str(scratch)
        submit_env["IFGYM_ARCHIVE_ROOT"] = str(archive_root)
    if plan.get("archive_requires_approval"):
        status = "unarchived" if plan.get("archive_status") == "unarchived" else "awaiting_approval"
        atomic_json(receipt, {"status": status, "source": str(run_dir),
                              "destination": str(destination), "command": command})
        print(f"Archive transfer requires separate approval; command recorded in {receipt}. "
              "No archive job submitted.", flush=True)
        return
    atomic_json(receipt, {"status": "submitting", "dependency": f"afterok:{job_id}",
                          "source": str(run_dir), "destination": str(destination), "command": command})
    try:
        result = subprocess.run(command, env=submit_env, capture_output=True, text=True, check=True, timeout=30)
        output = (result.stdout + result.stderr).strip()
        matches = re.findall(r"(?:Submitted batch job |job(?:\s+id)?[:= ]+)([0-9]+)", output, re.IGNORECASE)
        archive_job_id = matches[-1] if matches else None
        atomic_json(receipt, {"status": "submitted", "job_id": archive_job_id,
                              "dependency": f"afterok:{job_id}", "source": str(run_dir),
                              "destination": str(destination), "command": command, "output": output})
        print(f"Archive stage-out submitted{f' as job {archive_job_id}' if archive_job_id else ''}; "
              f"receipt: {receipt}", flush=True)
    except (OSError, subprocess.SubprocessError) as error:
        detail = getattr(error, "stderr", None) or str(error)
        atomic_json(receipt, {"status": "submission_failed", "dependency": f"afterok:{job_id}",
                              "source": str(run_dir), "destination": str(destination),
                              "command": command, "error": detail})
        print(f"Training completed, but archive stage-out was not submitted: {detail}. "
              f"Retry with: {' '.join(command)}; receipt: {receipt}", flush=True)


def run_single_allocation(plan: dict, arguments: list[str]) -> None:
    """Isolate phase drivers so model actors and logger state cannot carry over.

    Each subprocess is a fresh Ray driver in this existing allocation. No sbatch,
    salloc or srun is issued here, and an incomplete phase is never retried.
    """
    run_dir = Path(plan["run_dir"])
    job_id, deadline = allocation_context(plan)
    configure_allocated_kisti_runtime(plan, job_id)
    with (run_dir / "allocation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for _ in plan["phases"]:
            phase, _ = select_phase(plan)
            if phase is None or time.time() >= deadline:
                break
            subprocess.run([sys.executable, str(Path(__file__).resolve()),
                            "--ifgym-phase-child", *arguments], check=True)
            next_phase, _ = select_phase(plan)
            if next_phase is not None and next_phase["name"] == phase["name"]:
                print(f"Allocation stopped in {phase['name']}; checkpoint retained. "
                      "A continuation requires manual review and submission.", flush=True)
                break
        phase, previous = select_phase(plan)
        if phase is not None:
            print(f"Curriculum incomplete; next phase: {phase['name']}. No jobs submitted.", flush=True)
            return
        if previous:
            atomic_json(run_dir / "complete.json", {
                "total_steps": int(previous["total_steps"]), "checkpoint": previous["checkpoint"],
            })
            submit_archive(plan, job_id)


def main() -> None:
    phase_child = "--ifgym-phase-child" in sys.argv
    if phase_child:
        sys.argv.remove("--ifgym-phase-child")
    manifest_args = [arg.split("=", 1)[1] for arg in sys.argv[1:] if arg.startswith("++ifgym_manifest=")]
    if len(manifest_args) != 1:
        raise ValueError("exactly one ++ifgym_manifest=/path/plan.json override is required")
    manifest = Path(manifest_args[0])
    plan = json.loads(manifest.read_text())
    run_dir = Path(plan["run_dir"])
    require_scratch_run(run_dir)
    single_allocation = bool(plan.get("single_allocation"))
    if single_allocation and (plan.get("site") != "hangang" or plan["model"] != "apertus8b"):
        raise ValueError("single-allocation mode requires HANGANG Apertus")
    if phase_child and not single_allocation:
        raise ValueError("phase child requires a single-allocation plan")
    if single_allocation and not phase_child:
        run_single_allocation(plan, sys.argv[1:])
        return
    job_id, deadline = allocation_context(plan)
    lock = (run_dir / "training.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    phase, previous = select_phase(plan)
    if phase is None:
        if previous and not (run_dir / "complete.json").exists():
            atomic_json(run_dir / "complete.json",
                        {"total_steps": int(previous["total_steps"]), "checkpoint": previous["checkpoint"]})
        if previous:
            submit_archive(plan, job_id)
        print("Curriculum already complete", flush=True)
        return
    nccl_env = configure_allocated_kisti_runtime(plan, job_id, record=True)
    prepare_shared_dataset_cache(plan, manifest, job_id)
    if nccl_env and not plan.get("shared_dataset_cache") and not plan.get("reusable_gym_environment"):
        atomic_json(manifest, plan)
    for key in ("train", "validation"):
        path = Path(phase[key])
        stat = path.stat()
        if {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns} != plan["wrapped_inventory"][str(path)]:
            raise ValueError(f"wrapped data changed since submission: {path}")
    if time.time() >= deadline:
        raise RuntimeError("allocation save deadline already passed")
    segment_dir = run_dir / "segments"
    segment_dir.mkdir(exist_ok=True)
    segment = max((int(p.stem) for p in segment_dir.glob("*.json")), default=0) + 1
    name = f"{plan['run_id']}-{phase['name']}-j{segment:04d}"
    atomic_json(segment_dir / f"{segment:04d}.json", {"job_id": job_id, "phase": phase["name"], "name": name})
    start_step = int(previous["total_steps"]) if previous else 0
    directory = Path(phase["checkpoint_dir"])
    checkpoint = latest_checkpoint(directory)
    if plan.get("checkpoint_retention_scope") == "run" and segment > 1 and checkpoint is None:
        raise RuntimeError("This run has prior training segments but no complete recovery checkpoint; "
                           "refusing to silently restart from base weights")
    async_mode = plan_async_mode(plan)
    if checkpoint is None and previous:
        checkpoint = seed_phase(Path(previous["checkpoint"]), directory, async_mode=async_mode)
    info = checkpoint_info(checkpoint) if checkpoint else {}
    before_step = int(info.get("total_steps", start_step))
    # Already-finalized progress may exist if submission failed after the last save.
    complete = before_step >= start_step + phase["minimum_steps"]
    config_index = sys.argv.index("--config") + 1
    config_path = sys.argv[config_index]
    if not complete:
        runtime_overrides = prepare_reusable_environment_overrides(plan, config_path, manifest, job_id)
        import nemo_rl.algorithms.grpo as grpo
        from runtime import install, install_sparse_rollout_logging
        interval = plan.get("rollout_save_interval")
        if interval is not None:
            if plan.get("site") != "hangang":
                raise ValueError("sparse rollout logging requires HANGANG")
            install_sparse_rollout_logging(grpo, interval)
        runtime_context = phase_runtime_context(plan, phase, start_step, before_step)
        os.environ.update(
            IFGYM_PHASE_MAX_STEPS=str(runtime_context["max_num_steps"]),
            IFGYM_PHASE_MAX_EPOCHS=str(runtime_context["max_num_epochs"]),
            IFGYM_SCHEDULER_HORIZON=str(runtime_context["scheduler_horizon"]),
        )
        scheduler_enabled = bool(plan.get("scheduler_enabled", async_mode))
        install(grpo,
                scheduler_horizon=(runtime_context["scheduler_horizon"]
                                   if scheduler_enabled and int(plan.get("version", 1)) < 2 else None),
                scheduler_from_config=scheduler_enabled and int(plan.get("version", 1)) >= 2)
        sys.argv = replace_phase_overrides(
            sys.argv, phase_overrides(plan, phase, start_step, name, before_step) + runtime_overrides)
        # Keep the original trainer entry point and setup/shutdown behavior.
        runpy.run_path("/opt/nemo-rl/examples/nemo_gym/run_grpo_nemo_gym.py", run_name="__main__")
        checkpoint = latest_checkpoint(directory)
        if checkpoint is None:
            raise RuntimeError("trainer returned without a finalized checkpoint")
        info = checkpoint_info(checkpoint)
        if int(info["total_steps"]) <= before_step:
            raise RuntimeError("trainer made no checkpointed progress; stopping the chain")
        complete = int(info["total_steps"]) >= start_step + phase["minimum_steps"]
    if complete:
        atomic_json(run_dir / "completed" / f"{phase['name']}.json",
                    {"checkpoint": str(checkpoint), "total_steps": int(info["total_steps"]), "phase": phase["name"]})
    if single_allocation:
        # The parent driver advances phases; children must never submit jobs.
        return
    next_phase, _ = select_phase(plan)
    if next_phase is not None:
        submit_next(plan, config_path, segment + 1, next_phase["name"], job_id)
    else:
        atomic_json(run_dir / "complete.json", {"total_steps": int(info["total_steps"]), "checkpoint": str(checkpoint)})
        print(f"Curriculum complete; final checkpoint: {checkpoint}", flush=True)
        submit_archive(plan, job_id)


if __name__ == "__main__":
    main()
