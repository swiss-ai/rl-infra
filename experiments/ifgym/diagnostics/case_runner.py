#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one IFGym context/packing case against a shared exact rollout cache."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile
from typing import Any


CASES: dict[str, dict[str, Any]] = {
    "16k-pack32k": {"context": 16384, "packing": 32768, "attention": None, "cache": "record"},
    "32k-pack32k": {"context": 32768, "packing": 32768, "attention": None, "cache": "replay"},
    "32k-pack16k": {"context": 32768, "packing": 16384, "attention": None, "cache": "replay"},
    "32k-sdpa": {"context": 32768, "packing": None, "attention": "sdpa", "cache": "replay"},
}
TRAIN_SCRIPT = Path("examples/nemo_gym/run_grpo_nemo_gym.py")


def case_overrides(case_name: str, output_dir: Path, extra: list[str] | None = None) -> list[str]:
    case = CASES[case_name]
    overrides = [
        f"policy.max_total_sequence_length={case['context']}",
        "grpo.max_num_steps=1",
        "grpo.max_num_epochs=1",
        "grpo.num_prompts_per_step=32",
        "grpo.num_generations_per_prompt=16",
        "grpo.val_at_start=false",
        "grpo.val_at_end=false",
        "grpo.val_period=0",
        # Keep generation fixed at the debug run's 2,048-token cap even when
        # max_total_sequence_length is a Hydra interpolation in another recipe.
        "policy.generation.max_new_tokens=2048",
        "data.shuffle=false",
        "checkpointing.enabled=false",
        "logger.wandb_enabled=true",
        f"logger.log_dir={output_dir / 'logs'}",
        f"checkpointing.checkpoint_dir={output_dir / 'checkpoints'}",
    ]
    if case["packing"] is None:
        overrides.append("++policy.sequence_packing.enabled=false")
    else:
        overrides.extend(
            [
                "++policy.sequence_packing.enabled=true",
                f"++policy.sequence_packing.train_mb_tokens={case['packing']}",
                f"++policy.sequence_packing.logprob_mb_tokens={case['packing']}",
                "++policy.sequence_packing.algorithm=modified_first_fit_decreasing",
            ]
        )
    if case["attention"]:
        overrides.append(f"++policy.automodel_kwargs.attn_implementation={case['attention']}")
    # Caller-provided debug/data overrides come first so these diagnostic controls
    # remain identical and explicit in every case.
    return list(extra or []) + overrides


def _parse_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=tuple(CASES), required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-config", "--config", dest="base_config", type=Path, required=True)
    args, overrides = parser.parse_known_args(argv)
    return args, overrides


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fixed_settings_hash(resolved: dict[str, Any]) -> str:
    """Hash the resolved config after removing only expected case-specific values."""
    fixed = copy.deepcopy(resolved)
    policy = fixed.get("policy", {})
    policy.pop("max_total_sequence_length", None)
    packing = policy.get("sequence_packing")
    if isinstance(packing, dict):
        enabled = packing.get("enabled", False)
        for key in ("enabled", "train_mb_tokens", "logprob_mb_tokens"):
            packing.pop(key, None)
        if not enabled:
            packing.setdefault("algorithm", "modified_first_fit_decreasing")
    automodel_kwargs = policy.get("automodel_kwargs")
    if isinstance(automodel_kwargs, dict):
        automodel_kwargs.pop("attn_implementation", None)
        if not automodel_kwargs:
            policy.pop("automodel_kwargs", None)
    (policy.get("generation", {}).get("vllm_cfg") or {}).pop("max_model_len", None)
    for backend_name in ("dtensor_cfg", "megatron_cfg"):
        env_vars = (policy.get(backend_name) or {}).get("env_vars")
        if isinstance(env_vars, dict):
            env_vars.pop("IFGYM_FA_PROBE_LOG", None)
    fixed.get("logger", {}).pop("log_dir", None)
    (fixed.get("logger", {}).get("wandb") or {}).pop("name", None)
    fixed.get("checkpointing", {}).pop("checkpoint_dir", None)
    fixed.get("env", {}).pop("rollout_dir", None)
    reward_shaping = fixed.get("grpo", {}).get("reward_shaping")
    if isinstance(reward_shaping, dict):
        reward_shaping.pop("max_response_length", None)
    dynamic_batching = policy.get("dynamic_batching")
    if isinstance(dynamic_batching, dict):
        dynamic_batching.pop("train_mb_tokens", None)
        dynamic_batching.pop("logprob_mb_tokens", None)
    generation = policy.get("generation", {})
    if isinstance(generation, dict):
        for backend in ("vllm_cfg", "mcore_generation_config", "trtllm_cfg"):
            config = generation.get(backend)
            if isinstance(config, dict):
                config.pop("max_model_len", None)
    return hashlib.sha256(
        json.dumps(fixed, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def _cache_result(original, cache: Path, manifest: Path, mode: str, fixed_hash: str):
    import torch

    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if mode == "replay":
            if not cache.is_file():
                raise FileNotFoundError(f"rollout cache does not exist: {cache}")
            return torch.load(cache, map_location="cpu", weights_only=False)
        result = original(*args, **kwargs)
        cache.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_path = tempfile.mkstemp(prefix=".rollout-", suffix=".pt", dir=cache.parent)
        os.close(fd)
        try:
            torch.save(result, temp_path)
            with open(temp_path, "rb") as saved:
                os.fsync(saved.fileno())
            os.replace(temp_path, cache)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)
        write_cache_manifest(manifest, fixed_hash=fixed_hash, cache_hash=_sha256(cache))
        # Train from a separate CPU object so the cached object cannot be mutated.
        return torch.load(cache, map_location="cpu", weights_only=False)

    return wrapped


def write_cache_manifest(path: Path, *, fixed_hash: str, cache_hash: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": 1, "fixed_settings_sha256": fixed_hash, "cache_sha256": cache_hash}
    fd, temporary = tempfile.mkstemp(prefix=".cache-manifest-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def verify_cache_manifest(cache: Path, manifest: Path, expected_fixed_hash: str) -> None:
    if not cache.is_file() or not manifest.is_file():
        raise FileNotFoundError("rollout cache or its manifest is missing")
    recorded = json.loads(manifest.read_text(encoding="utf-8"))
    if recorded.get("fixed_settings_sha256") != expected_fixed_hash:
        raise ValueError("rollout cache fixed settings do not match this case")
    if recorded.get("cache_sha256") != _sha256(cache):
        raise ValueError("rollout cache checksum does not match its manifest")


def _effective_config(config_path: Path, overrides: list[str]) -> dict[str, Any]:
    from omegaconf import OmegaConf
    from nemo_rl.algorithms.grpo import MasterConfig
    from nemo_rl.utils.config import load_config, parse_hydra_overrides, register_omegaconf_resolvers

    register_omegaconf_resolvers()
    cfg = parse_hydra_overrides(load_config(str(config_path)), overrides)
    resolved = OmegaConf.to_container(cfg, resolve=True)
    MasterConfig(**resolved)
    return resolved


def _sequence_lengths(rollout_result: Any) -> list[int] | None:
    lengths = rollout_result.final_batch.get("input_lengths")
    if lengths is None:
        return None
    if hasattr(lengths, "detach"):
        return [int(value) for value in lengths.detach().cpu().reshape(-1).tolist()]
    return [int(value) for value in lengths]


def run_case(args: argparse.Namespace, extra_overrides: list[str]) -> int:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.cache = args.cache.resolve()
    manifest_path = Path(str(args.cache) + ".json")
    mode = CASES[args.case]["cache"]
    if mode == "record" and (args.cache.exists() or manifest_path.exists()):
        raise FileExistsError(f"refusing to overwrite existing rollout cache: {args.cache}")

    overrides = case_overrides(args.case, args.output_dir.resolve(), extra_overrides)

    # Worker interpreters inherit these before Ray starts and import sitecustomize
    # from PYTHONPATH, including workers that import torch only after startup.
    diag_dir = str(Path(__file__).resolve().parent)
    existing_pythonpath = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = diag_dir + (os.pathsep + existing_pythonpath if existing_pythonpath else "")
    os.environ["IFGYM_FA_PROBE_LOG"] = str(args.output_dir.resolve() / "fa_probe")
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"

    resolved = _effective_config(args.base_config.resolve(), overrides)
    case = CASES[args.case]
    fixed_hash = fixed_settings_hash(resolved)
    if mode == "replay":
        verify_cache_manifest(args.cache, manifest_path, fixed_hash)

    import nemo_rl.algorithms.grpo as grpo
    import nemo_rl.experience.rollouts as rollouts

    wrapper = _cache_result(
        rollouts.run_nemo_gym_rollout_sync,
        args.cache,
        manifest_path,
        mode,
        fixed_hash,
    )
    rollouts.run_nemo_gym_rollout_sync = wrapper
    grpo.run_nemo_gym_rollout_sync = wrapper

    metadata: dict[str, Any] = {
        "case": args.case,
        "cache_mode": mode,
        "base_config": str(args.base_config.resolve()),
        "context_tokens": case["context"],
        "packing_tokens": case["packing"],
        "attention_implementation": case["attention"],
        "settings_sha256": hashlib.sha256(
            json.dumps(resolved, sort_keys=True, separators=(",", ":"), default=str).encode()
        ).hexdigest(),
        "fixed_settings_sha256": fixed_hash,
        "rollout_cache_manifest": str(manifest_path),
        "settings": {
            "prompts": resolved["grpo"]["num_prompts_per_step"],
            "generations_per_prompt": resolved["grpo"]["num_generations_per_prompt"],
            "train_global_batch_size": resolved["policy"]["train_global_batch_size"],
            "train_micro_batch_size": resolved["policy"]["train_micro_batch_size"],
            "validation": [resolved["grpo"]["val_at_start"], resolved["grpo"]["val_at_end"], resolved["grpo"]["val_period"]],
        },
        "context_derived_settings": {
            "reward_max_response_length": (resolved.get("grpo", {}).get("reward_shaping") or {}).get("max_response_length"),
            "dynamic_batching_train_mb_tokens": (resolved["policy"].get("dynamic_batching") or {}).get("train_mb_tokens"),
            "dynamic_batching_logprob_mb_tokens": (resolved["policy"].get("dynamic_batching") or {}).get("logprob_mb_tokens"),
            "generation_model_lengths": {
                backend: config.get("max_model_len")
                for backend in ("vllm_cfg", "mcore_generation_config", "trtllm_cfg")
                if isinstance((config := (resolved["policy"].get("generation") or {}).get(backend)), dict)
                and "max_model_len" in config
            },
        },
    }
    script = Path(os.environ.get("IFGYM_DIAG_TRAIN_SCRIPT", str(TRAIN_SCRIPT)))
    if not script.is_absolute():
        script = Path.cwd() / script
    sys.argv = [str(script), "--config", str(args.base_config.resolve()), *overrides]
    failure: BaseException | None = None
    try:
        runpy.run_path(str(script), run_name="__main__")
        metadata["training_status"] = "complete"
    except BaseException as exc:
        metadata["training_status"] = "failed"
        metadata["exception_type"] = type(exc).__name__
        failure = exc
    finally:
        try:
            import ray

            if ray.is_initialized():
                ray.shutdown()
        except Exception:
            pass

    if args.cache.is_file():
        metadata["rollout_cache_sha256"] = _sha256(args.cache)
    args.output_dir.joinpath("case.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if failure is not None:
        raise failure
    return 0


def main(argv: list[str] | None = None) -> int:
    args, extra = _parse_args(sys.argv[1:] if argv is None else argv)
    return run_case(args, extra)


if __name__ == "__main__":
    raise SystemExit(main())
