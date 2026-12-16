"""Runtime adjustments for IFGym without checkpoint hooks.

The pinned NeMo-RL checkout stays untouched. This module patches the imported
GRPO module in memory before ``examples/run_grpo.py`` is executed.
"""

from __future__ import annotations

import importlib
import re
from contextvars import ContextVar
from functools import wraps
from types import ModuleType
from typing import Any, Mapping


def save_rollout_payload(filename: str, interval: int) -> bool:
    """Use one-based training steps for both local log and raw Gym dumps."""
    if type(interval) is not int or interval < 0:
        raise ValueError("rollout interval must be a non-negative integer; zero disables payloads")
    match = re.fullmatch(r"(train_data_step|train_weights|val_data_step|validation_step)(\d+)\.jsonl", filename)
    if match is None:
        return True
    if interval == 0:
        return False
    step = int(match[2]) + (1 if match[1] == "train_weights" else 0)
    return step % interval == 0


def _patch_rollout_logger(logger_class: type, interval: int) -> None:
    """Gate detailed payloads only; retain scalar, timing and histogram metrics."""
    if getattr(logger_class, "__ifgym_rollout_interval__", None) is not None:
        raise RuntimeError("sparse rollout logging is already installed")
    original_dump = logger_class.log_batched_dict_as_jsonl
    original_metrics = logger_class.log_metrics

    def dump(self: Any, to_log: Any, filename: str) -> Any:
        if save_rollout_payload(filename, interval):
            return original_dump(self, to_log, filename)
        return None

    def log_metrics(self: Any, metrics: dict, step: int, prefix: str = "",
                step_metric: str | None = None, step_finished: bool = False) -> Any:
        if interval == 0 or step % interval:
            metrics = {key: value for key, value in metrics.items() if "full_result" not in key}
        return original_metrics(self, metrics, step, prefix=prefix,
                                step_metric=step_metric, step_finished=step_finished)

    logger_class.log_batched_dict_as_jsonl = dump
    logger_class.log_metrics = log_metrics
    logger_class.__ifgym_rollout_interval__ = interval


def install_sparse_rollout_logging(grpo_module: ModuleType, interval: int) -> None:
    """KISTI driver opt-in: leave the pinned checkout and shared YAML untouched."""
    save_rollout_payload("train_data_step1.jsonl", interval)
    _patch_rollout_logger(grpo_module.Logger, interval)
    rollouts = importlib.import_module("nemo_rl.experience.rollouts")
    original = rollouts.nemo_gym_rollout_dump_path

    def dump_path(env_config: dict, filename: str) -> str | None:
        return original(env_config, filename) if save_rollout_payload(filename, interval) else None

    # GRPO imports this symbol directly, so replace both references.
    rollouts.nemo_gym_rollout_dump_path = dump_path
    grpo_module.nemo_gym_rollout_dump_path = dump_path


def install_validation_reward_metrics(grpo_module: ModuleType) -> None:
    """Report validation reward over graded Gym rollouts and log grade coverage."""
    from nemo_rl.experience.metric_utils import calculate_single_metric

    validate = grpo_module.validate
    rollout = grpo_module.run_nemo_gym_rollout_sync
    observed = ContextVar("ifgym_validation_batches", default=None)

    @wraps(rollout)
    def rollout_with_validation_capture(*args: Any, **kwargs: Any) -> Any:
        result = rollout(*args, **kwargs)
        if (batches := observed.get()) is not None:
            batch = result.final_batch
            rewards = batch["total_reward"].tolist()
            mask = batch.get("mask_sample")
            batches.append((rewards, mask.tolist() if hasattr(mask, "tolist") else mask))
        return result

    @wraps(validate)
    def validate_with_grade_coverage(*args: Any, **kwargs: Any) -> Any:
        batches = []
        token = observed.set(batches)
        try:
            metrics, timings = validate(*args, **kwargs)
        finally:
            observed.reset(token)

        if not batches or any(mask is None for _, mask in batches):
            return metrics, timings

        graded = [
            reward
            for rewards, mask in batches
            for reward, unresolved in zip(rewards, mask, strict=True)
            if not unresolved
        ]
        total = sum(len(rewards) for rewards, _ in batches)
        metrics = {key: value for key, value in metrics.items() if not key.startswith("total_reward/")}
        metrics.update({
            "grade_coverage": len(graded) / total if total else 0.0,
            "num_graded": len(graded),
            "num_unresolved": total - len(graded),
            "num_validation_rollouts": total,
        })
        if graded:
            metrics.update(calculate_single_metric(graded, len(graded), "total_reward"))
        mean_reward = metrics.get("total_reward/mean")
        mean_text = "unavailable" if mean_reward is None else f"{mean_reward:.4f}"
        print(f"  IFGym validation reward {mean_text} over {len(graded)}/{total} graded rollouts", flush=True)
        return metrics, timings

    grpo_module.run_nemo_gym_rollout_sync = rollout_with_validation_capture
    grpo_module.validate = validate_with_grade_coverage


def _patch_loader(grpo_module: ModuleType) -> None:
    original = getattr(grpo_module, "StatefulDataLoader", None)
    if original is None or getattr(original, "__ifgym_preserve_drop_last__", False):
        return

    class IFGymStatefulDataLoader(original):
        __ifgym_preserve_drop_last__ = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs.setdefault("drop_last", False)
            super().__init__(*args, **kwargs)

    IFGymStatefulDataLoader.__name__ = "IFGymStatefulDataLoader"
    grpo_module.StatefulDataLoader = IFGymStatefulDataLoader


def _patch_scheduler_setup(
    grpo_module: ModuleType,
    scheduler_horizon: int | None,
    *,
    scheduler_from_config: bool = False,
) -> None:
    """Adapt explicit IFGym scheduler YAML values after Pydantic config validation."""
    if scheduler_horizon is None and not scheduler_from_config:
        return
    if scheduler_horizon is not None and scheduler_horizon < 1:
        raise ValueError("scheduler_horizon must be positive")
    original = getattr(grpo_module, "setup", None)
    if original is None:
        raise RuntimeError("pinned GRPO module has no setup function")
    if getattr(original, "__ifgym_scheduler_patched__", False):
        raise RuntimeError("GRPO scheduler setup hook is already installed")

    def setup_with_scheduler_horizon(master_config: Any, *args: Any, **kwargs: Any) -> Any:
        policy = master_config.policy
        megatron_cfg = policy.get("megatron_cfg")
        if not isinstance(megatron_cfg, dict) or not megatron_cfg.get("enabled", False):
            raise RuntimeError("scheduler horizon hook expected enabled Megatron policy")
        scheduler = megatron_cfg.get("scheduler")
        if not isinstance(scheduler, dict):
            raise RuntimeError("Megatron scheduler config must be a mutable mapping")
        if scheduler_from_config:
            if isinstance(master_config, Mapping):
                extra = master_config.get("ifgym", {})
            else:
                extras = getattr(master_config, "__pydantic_extra__", None) or {}
                extra = extras.get("ifgym", {})
            binding = extra.get("scheduler") if isinstance(extra, Mapping) else None
            if not isinstance(binding, Mapping):
                raise RuntimeError("selected IFGym YAML must define ifgym.scheduler")
            horizon = binding.get("lr_decay_iters")
            use_checkpoint = binding.get("use_checkpoint_opt_param_scheduler")
            if type(horizon) is not int or horizon < 1 or type(use_checkpoint) is not bool:
                raise ValueError("ifgym.scheduler must provide positive integer lr_decay_iters and boolean use_checkpoint_opt_param_scheduler")
            scheduler["lr_decay_iters"] = horizon
            scheduler["use_checkpoint_opt_param_scheduler"] = use_checkpoint
        else:
            # Legacy version-1 manifests retain their original Python horizon binding.
            scheduler["lr_decay_iters"] = scheduler_horizon
            scheduler["use_checkpoint_opt_param_scheduler"] = True
        return original(master_config, *args, **kwargs)

    setup_with_scheduler_horizon.__ifgym_scheduler_patched__ = True
    grpo_module.setup = setup_with_scheduler_horizon


def install(
    grpo_module: ModuleType,
    *,
    scheduler_horizon: int | None = None,
    scheduler_from_config: bool = False,
) -> None:
    """Install loader and scheduler compatibility; leave checkpointing to NeMo-RL."""
    _patch_loader(grpo_module)
    _patch_scheduler_setup(grpo_module, scheduler_horizon,
                           scheduler_from_config=scheduler_from_config)
