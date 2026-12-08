# SPDX-License-Identifier: Apache-2.0
"""Opt-in FlashAttention varlen metadata probe for isolated IFGym diagnostics.

Put this directory at the front of PYTHONPATH for the diagnostic run only and
set ``IFGYM_FA_PROBE_LOG`` to a writable path prefix (without a suffix).
"""

from __future__ import annotations

import builtins
import functools
import importlib.metadata
import inspect
import json
import os
import sys
import time
import traceback
from typing import Any


_PREFIX = os.environ.get("IFGYM_FA_PROBE_LOG")
_MODULE = "flash_attn.flash_attn_interface"
_PACKING_MODULES = {
    "nemo_rl.models.huggingface.common",
    "nemo_rl.models.automodel.data",
}
_PATCHED: set[int] = set()
# In pinned Automodel, processed microbatches are yielded lazily and the
# forward/backward loop completes each one before requesting the next. The
# latest packing snapshot therefore belongs to the kernel call being logged.
_LATEST_MICROBATCH_PACKING: dict[str, Any] | None = None
_MICROBATCH_PACKING_ID = 0
_FA27_VARLEN_BWD_ARGUMENTS = (
    "dout", "q", "k", "v", "out", "softmax_lse", "dq", "dk", "dv",
    "cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k",
    "dropout_p", "softmax_scale", "causal", "window_size_left",
    "window_size_right", "softcap", "alibi_slopes", "deterministic",
    "rng_state", "zero_tensors",
)
_TORCH_RUNTIME: dict[str, Any] | None = None


def _tensor_info(value: Any) -> dict[str, Any] | None:
    if not hasattr(value, "shape") or not hasattr(value, "dtype"):
        return None
    try:
        shape = [int(dim) for dim in value.shape]
        strides = [int(dim) for dim in value.stride()]
        return {
            "shape": shape,
            "dtype": str(value.dtype),
            "device": str(value.device),
            "stride": strides,
            "requires_grad": bool(value.requires_grad),
        }
    except Exception:
        return {"metadata_error": True}


def _cu_info(value: Any, expected_total: int | None) -> dict[str, Any] | None:
    info = _tensor_info(value)
    if info is None:
        return None
    result: dict[str, Any] = {"tensor": info}
    try:
        values = value.detach().to(device="cpu", dtype=None).reshape(-1).tolist()
        values = [int(item) for item in values]
        lengths = [right - left for left, right in zip(values, values[1:])]
        result.update(
            values=values,
            n_sequences=len(lengths),
            monotonic=all(right >= left for left, right in zip(values, values[1:])),
            starts_at_zero=bool(values) and values[0] == 0,
            ends_at_expected_total=expected_total is None or (bool(values) and values[-1] == expected_total),
            max_length=max(lengths, default=0),
            total_tokens=values[-1] if values else None,
        )
    except Exception:
        result["values_unavailable"] = True
    return result


def _int_values(value: Any) -> list[int]:
    if hasattr(value, "detach"):
        value = value.detach().to(device="cpu", dtype=None).reshape(-1).tolist()
    return [int(item) for item in value]


def _result_value(result: Any, name: str) -> Any:
    if isinstance(result, dict):
        return result.get(name)
    return getattr(result, name, None)


def _wrap_microbatch_lengths(module: Any) -> None:
    global _LATEST_MICROBATCH_PACKING
    original = getattr(module, "get_flash_attention_kwargs", None)
    if (
        not callable(original)
        or id(original) in _PATCHED
        or getattr(original, "__ifgym_probe_wrapped__", False)
    ):
        return
    _PATCHED.add(id(original))

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        global _LATEST_MICROBATCH_PACKING, _MICROBATCH_PACKING_ID
        result = original(*args, **kwargs)
        try:
            bound = inspect.signature(original).bind_partial(*args, **kwargs).arguments
            input_lengths = _int_values(bound["input_lengths"])
            expected_cu = _int_values(_result_value(result, "cu_seqlens_q"))
            expected_total = sum(input_lengths)
            max_sequence = max(input_lengths, default=0)
            expected = {
                "microbatch_packing_id": _MICROBATCH_PACKING_ID,
                "input_lengths": input_lengths,
                # Automodel passes packed_sequence_size=[len(input_lengths)] for
                # this FlashAttention path, so this is one packed group.
                "packed_group_lengths": [input_lengths],
                "expected_cu_seqlens_q": expected_cu,
                "expected_total_tokens": expected_total,
                "expected_max_sequence_length": max_sequence,
            }
            _MICROBATCH_PACKING_ID += 1
            _LATEST_MICROBATCH_PACKING = expected
            _log({"event": "automodel_microbatch_packing", **expected})
        except Exception as exc:
            _LATEST_MICROBATCH_PACKING = None
            _log({
                "event": "automodel_microbatch_packing",
                "metadata_error": type(exc).__name__,
            })
        return result

    wrapped.__ifgym_probe_wrapped__ = True
    setattr(module, "get_flash_attention_kwargs", wrapped)


def _bind_arguments(function: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    # torch.ops OpOverloads expose a generic (*args, **kwargs) Python signature;
    # their schema retains the real operator argument names.
    schema_arguments = getattr(getattr(function, "_schema", None), "arguments", None)
    if schema_arguments:
        names = [argument.name for argument in schema_arguments]
        bound = {name: value for name, value in zip(names, args)}
        bound.update(kwargs)
        return bound

    try:
        bound = inspect.signature(function).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        bound = {f"arg_{index}": value for index, value in enumerate(args)} | kwargs
    if "q" not in bound and args:
        # Explicit ABI for FlashAttention 2.7.4's varlen backward operator.
        # Keep this fallback because OpOverload signatures may be generic and
        # alternate builds may omit the inspectable _schema attribute.
        bound = {name: value for name, value in zip(_FA27_VARLEN_BWD_ARGUMENTS, args)}
        bound.update(kwargs)
    return bound


def _metadata(function: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    bound = _bind_arguments(function, args, kwargs)

    tensors: dict[str, Any] = {}
    scalars: dict[str, Any] = {}
    for name, value in bound.items():
        info = _tensor_info(value)
        if info is not None:
            tensors[name] = info
        elif isinstance(value, (int, float, bool)) or value is None:
            scalars[name] = value

    q = bound.get("q")
    k = bound.get("k")
    q_total = int(q.shape[0]) if hasattr(q, "shape") and len(q.shape) else None
    k_total = int(k.shape[0]) if hasattr(k, "shape") and len(k.shape) else None
    cu_q = bound.get("cu_seqlens_q")
    cu_k = bound.get("cu_seqlens_k")
    cu_q_metadata = _cu_info(cu_q, q_total)
    cu_k_metadata = _cu_info(cu_k, k_total)
    declared_q = bound.get("max_seqlen_q")
    declared_k = bound.get("max_seqlen_k")
    expected_cu_q = (
        _LATEST_MICROBATCH_PACKING.get("expected_cu_seqlens_q")
        if _LATEST_MICROBATCH_PACKING is not None else None
    )
    actual_cu_q = cu_q_metadata.get("values") if cu_q_metadata else None
    return {
        "tensors": tensors,
        "scalars": scalars,
        "cu_seqlens_q": cu_q_metadata,
        "cu_seqlens_k": cu_k_metadata,
        "qkv_token_totals": {
            "q": q_total,
            "k": k_total,
            "v": int(bound["v"].shape[0])
            if hasattr(bound.get("v"), "shape") and len(bound["v"].shape)
            else None,
        },
        "true_max_sequence_lengths": {
            "q": cu_q_metadata.get("max_length") if cu_q_metadata else None,
            "k": cu_k_metadata.get("max_length") if cu_k_metadata else None,
        },
        "max_sequence_checks": {
            "q_matches_declared": (
                cu_q_metadata is not None and declared_q is not None
                and cu_q_metadata.get("max_length") == int(declared_q)
            ),
            "k_matches_declared": (
                cu_k_metadata is not None and declared_k is not None
                and cu_k_metadata.get("max_length") == int(declared_k)
            ),
        },
        "expected_microbatch_packing": (
            {
                "microbatch_packing_id": _LATEST_MICROBATCH_PACKING["microbatch_packing_id"],
                "num_input_sequences": len(_LATEST_MICROBATCH_PACKING["input_lengths"]),
                "expected_total_tokens": _LATEST_MICROBATCH_PACKING["expected_total_tokens"],
                "expected_max_sequence_length": _LATEST_MICROBATCH_PACKING["expected_max_sequence_length"],
            }
            if _LATEST_MICROBATCH_PACKING is not None else None
        ),
        "q_boundaries_match_microbatch_lengths": (
            actual_cu_q == expected_cu_q if expected_cu_q is not None else None
        ),
    }


def _log(event: dict[str, Any]) -> None:
    if not _PREFIX:
        return
    rank = os.environ.get("RANK", os.environ.get("LOCAL_RANK", "unknown"))
    path = f"{_PREFIX}.rank-{rank}.pid-{os.getpid()}.jsonl"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    event.update(
        timestamp=time.time(),
        pid=os.getpid(),
        rank=rank,
        cuda_launch_blocking=os.environ.get("CUDA_LAUNCH_BLOCKING"),
        torch_show_cpp_stacktraces=os.environ.get("TORCH_SHOW_CPP_STACKTRACES"),
        versions={name: _version(distribution) for name, distribution in {
            "torch": "torch", "transformers": "transformers", "flash_attn": "flash-attn"
        }.items()},
        torch_runtime=_torch_runtime(),
    )
    with open(path, "a", encoding="utf-8") as output:
        output.write(json.dumps(event, sort_keys=True, default=str) + "\n")
        output.flush()


def _version(distribution: str) -> str | None:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_runtime() -> dict[str, Any] | None:
    global _TORCH_RUNTIME
    if _TORCH_RUNTIME is not None:
        return _TORCH_RUNTIME
    torch = sys.modules.get("torch")
    if torch is None:
        return None

    version = getattr(torch, "version", None)
    runtime: dict[str, Any] = {
        "torch_version": getattr(torch, "__version__", None),
        "cuda_version": getattr(version, "cuda", None),
    }
    try:
        cuda = torch.cuda
        if cuda.is_available():
            device_index = int(cuda.current_device())
            props = cuda.get_device_properties(device_index)
            runtime.update(
                device_index=device_index,
                device_name=str(props.name),
                compute_capability=[int(props.major), int(props.minor)],
            )
    except Exception as exc:
        runtime["device_metadata_error"] = type(exc).__name__
    _TORCH_RUNTIME = runtime
    return runtime


def _wrap(module: Any, name: str) -> None:
    original = getattr(module, name, None)
    if (
        not callable(original)
        or id(original) in _PATCHED
        or getattr(original, "__ifgym_probe_wrapped__", False)
    ):
        return
    _PATCHED.add(id(original))

    @functools.wraps(original)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        record = {
            "event": "flash_attn_varlen_backward",
            "function": name,
            "phase": "before",
            "metadata": _metadata(original, args, kwargs),
            "runtime": {"python": sys.version.split()[0]},
        }
        _log(record)
        try:
            result = original(*args, **kwargs)
            # Synchronize only in this opt-in diagnostic process to surface an
            # asynchronous kernel fault at the varlen backward call site.
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
            except ImportError:
                pass
            _log({"event": "flash_attn_varlen_backward", "function": name, "phase": "after"})
            return result
        except BaseException as exc:
            _log({
                "event": "flash_attn_varlen_backward",
                "function": name,
                "phase": "exception",
                "exception_type": type(exc).__name__,
                "traceback": [
                    {"file": frame.filename, "line": frame.lineno, "function": frame.name}
                    for frame in traceback.extract_tb(exc.__traceback__)
                ],
            })
            raise

    wrapped.__ifgym_probe_wrapped__ = True
    setattr(module, name, wrapped)


def _patch_module(module: Any) -> None:
    module_name = getattr(module, "__name__", None)
    if module_name in _PACKING_MODULES:
        _wrap_microbatch_lengths(module)
        return
    if module_name != _MODULE:
        return
    _wrap(module, "_wrapped_flash_attn_varlen_backward")


if _PREFIX:
    # Set before torch/FlashAttention imports in this worker. The event records
    # these values so worker propagation can be checked from artifacts.
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
    os.environ["TORCH_SHOW_CPP_STACKTRACES"] = "1"

    _original_import = builtins.__import__

    @functools.wraps(_original_import)
    def _diagnostic_import(name: str, globals: Any = None, locals: Any = None,
                           fromlist: tuple[str, ...] = (), level: int = 0) -> Any:
        imported = _original_import(name, globals, locals, fromlist, level)
        for module_name in (_MODULE, *_PACKING_MODULES):
            module = sys.modules.get(module_name)
            if module is not None:
                _patch_module(module)
        return imported

    builtins.__import__ = _diagnostic_import
    for module_name in (_MODULE, *_PACKING_MODULES):
        module = sys.modules.get(module_name)
        if module is not None:
            _patch_module(module)
    _log({"event": "worker_start", "runtime": {"python": sys.version.split()[0]}})
