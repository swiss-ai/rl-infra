#!/usr/bin/env python3
"""Unit tests for Lean Expert RL Pipeline v3 (Patches 0072–0076 + configs + Gate #3).

Runs both:
  1. Inside the Clariden NeMo-RL container (PYTHONPATH=/opt/nemo-rl pytest ...)
  2. Locally against a patched NeMo-RL checkout (NEMO_RL_ROOT=/path/to/nemo-rl pytest ...)
"""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import httpx
import pytest
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[4]


def _ensure_nemo_rl_importable() -> Path | None:
    """Locate patched NeMo-RL root from NEMO_RL_ROOT or /opt/nemo-rl, stubbing ray if absent."""
    candidates = [
        Path(os.environ["NEMO_RL_ROOT"]) if os.environ.get("NEMO_RL_ROOT") else None,
        Path("/opt/nemo-rl"),
    ]
    found: Path | None = None
    for cand in candidates:
        if cand is not None and (cand / "nemo_rl" / "environments" / "lean_kimina_environment.py").is_file():
            found = cand
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            break

    # When running pure-Python/PyTorch tests locally without Ray installed, provide minimal stubs
    # so lean_kimina_environment.py and advantage_estimator.py can be imported directly.
    if found is not None and importlib.util.find_spec("ray") is None:
        ray_mod = types.ModuleType("ray")

        def _remote(*args, **kwargs):
            def _wrap(obj):
                return obj

            if len(args) == 1 and callable(args[0]) and not kwargs:
                return args[0]
            return _wrap

        ray_mod.remote = _remote  # type: ignore[attr-defined]
        ray_mod.get = lambda x: x  # type: ignore[attr-defined]
        sys.modules["ray"] = ray_mod

    return found


NEMO_RL_ROOT = _ensure_nemo_rl_importable()


def _load_module_from_file(mod_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(mod_name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _import_lean_env():
    if NEMO_RL_ROOT is None:
        pytest.skip("Patched NeMo-RL root not found (set NEMO_RL_ROOT or run inside container)")
    # Stub heavy optional imports only if nemo_rl package __init__ drags in container-only deps.
    try:
        return importlib.import_module("nemo_rl.environments.lean_kimina_environment")
    except ImportError:
        # Load the module directly with lightweight shims for type-only NeMo-RL imports.
        for pkg in ("nemo_rl", "nemo_rl.data", "nemo_rl.distributed", "nemo_rl.environments"):
            if pkg not in sys.modules:
                m = types.ModuleType(pkg)
                m.__path__ = [str(NEMO_RL_ROOT / pkg.replace(".", "/"))]  # type: ignore[attr-defined]
                sys.modules[pkg] = m
        if "nemo_rl.data.apertus2_format" not in sys.modules:
            ap_mod = types.ModuleType("nemo_rl.data.apertus2_format")

            class Apertus2Output:  # noqa: D101
                def __init__(self, think=None, reply=None, claim=None, error=None, truncated=False):
                    self.think = think
                    self.reply = reply
                    self.claim = claim
                    self.error = error
                    self.truncated = truncated

            ap_mod.Apertus2Output = Apertus2Output  # type: ignore[attr-defined]
            sys.modules["nemo_rl.data.apertus2_format"] = ap_mod
        if "nemo_rl.data.interfaces" not in sys.modules:
            di_mod = types.ModuleType("nemo_rl.data.interfaces")
            di_mod.LLMMessageLogType = list  # type: ignore[attr-defined]
            sys.modules["nemo_rl.data.interfaces"] = di_mod
        if "nemo_rl.distributed.batched_data_dict" not in sys.modules:
            bd_mod = types.ModuleType("nemo_rl.distributed.batched_data_dict")
            bd_mod.BatchedDataDict = dict  # type: ignore[attr-defined]
            sys.modules["nemo_rl.distributed.batched_data_dict"] = bd_mod
        if "nemo_rl.environments.interfaces" not in sys.modules:
            ei_mod = types.ModuleType("nemo_rl.environments.interfaces")

            class EnvironmentInterface:  # noqa: D101
                pass

            class EnvironmentReturn:  # noqa: D101
                pass

            ei_mod.EnvironmentInterface = EnvironmentInterface  # type: ignore[attr-defined]
            ei_mod.EnvironmentReturn = EnvironmentReturn  # type: ignore[attr-defined]
            sys.modules["nemo_rl.environments.interfaces"] = ei_mod
        if "nemo_rl.environments.metrics" not in sys.modules:
            em_mod = types.ModuleType("nemo_rl.environments.metrics")
            em_mod.calculate_pass_rate_per_prompt = lambda *a, **k: 0.0  # type: ignore[attr-defined]
            sys.modules["nemo_rl.environments.metrics"] = em_mod
        return _load_module_from_file(
            "nemo_rl.environments.lean_kimina_environment",
            NEMO_RL_ROOT / "nemo_rl" / "environments" / "lean_kimina_environment.py",
        )


def _import_advantage_estimator():
    if NEMO_RL_ROOT is None:
        pytest.skip("Patched NeMo-RL root not found (set NEMO_RL_ROOT or run inside container)")
    try:
        mod = importlib.import_module("nemo_rl.algorithms.advantage_estimator")
        if hasattr(mod, "AdvEstimatorConfig"):
            return mod
    except ImportError:
        pass
    for pkg in (
        "nemo_rl",
        "nemo_rl.algorithms",
        "nemo_rl.algorithms.loss",
        "nemo_rl.data",
    ):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            if not pkg.endswith("loss"):
                m.__path__ = [str(NEMO_RL_ROOT / pkg.replace(".", "/"))]  # type: ignore[attr-defined]
            sys.modules[pkg] = m
    sys.modules["nemo_rl.algorithms.loss"].ClippedPGLossConfig = dict  # type: ignore[attr-defined]
    if "transformers" not in sys.modules and importlib.util.find_spec("transformers") is None:
        tf_mod = types.ModuleType("transformers")
        tf_mod.AutoProcessor = object  # type: ignore[attr-defined]
        tf_mod.AutoTokenizer = object  # type: ignore[attr-defined]
        tf_mod.PreTrainedTokenizerBase = object  # type: ignore[attr-defined]
        sys.modules["transformers"] = tf_mod
    if "nemo_rl.data.chat_templates" not in sys.modules:
        ct_mod = types.ModuleType("nemo_rl.data.chat_templates")
        ct_mod.COMMON_CHAT_TEMPLATES = {}  # type: ignore[attr-defined]
        sys.modules["nemo_rl.data.chat_templates"] = ct_mod
    if "nemo_rl.data.deepseek_v4_tokenizer" not in sys.modules:
        ds_mod = types.ModuleType("nemo_rl.data.deepseek_v4_tokenizer")
        ds_mod.get_deepseek_v4_tokenizer = lambda *a, **k: None  # type: ignore[attr-defined]
        ds_mod.should_use_deepseek_v4_chat_template = lambda *a, **k: False  # type: ignore[attr-defined]
        sys.modules["nemo_rl.data.deepseek_v4_tokenizer"] = ds_mod
    if "nemo_rl.models" not in sys.modules:
        sys.modules["nemo_rl.models"] = types.ModuleType("nemo_rl.models")
    if "nemo_rl.models.policy" not in sys.modules:
        mp_mod = types.ModuleType("nemo_rl.models.policy")
        mp_mod.TokenizerConfig = dict  # type: ignore[attr-defined]
        sys.modules["nemo_rl.models.policy"] = mp_mod
    if "nemo_rl.utils" not in sys.modules:
        u_mod = types.ModuleType("nemo_rl.utils")
        u_mod.__path__ = []  # type: ignore[attr-defined]
        sys.modules["nemo_rl.utils"] = u_mod
    if "nemo_rl.utils.fastokens" not in sys.modules:
        fk_mod = types.ModuleType("nemo_rl.utils.fastokens")
        fk_mod.maybe_patch_fastokens = lambda x: x  # type: ignore[attr-defined]
        sys.modules["nemo_rl.utils.fastokens"] = fk_mod
    if "nemo_rl.utils.logger" not in sys.modules:
        lg_mod = types.ModuleType("nemo_rl.utils.logger")
        lg_mod.Logger = object  # type: ignore[attr-defined]
        sys.modules["nemo_rl.utils.logger"] = lg_mod
    # Load the REAL NeMo-RL nemo_rl/algorithms/utils.py (exact calculate_baseline_and_std_per_prompt, masked_mean, etc.)
    _load_module_from_file(
        "nemo_rl.algorithms.utils",
        NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "utils.py",
    )
    return _load_module_from_file(
        "nemo_rl.algorithms.advantage_estimator",
        NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "advantage_estimator.py",
    )


# ===========================================================================
# 1. Patch 0072: Async Reward Awaiting (No 32-Thread Bottleneck)
# ===========================================================================


def test_patch0072_await_env_future_concurrency():
    """Verify Patch 0072's _await_env_future awaits 96 awaitables concurrently on the event loop."""
    if NEMO_RL_ROOT is None:
        pytest.skip("Patched NeMo-RL root not found")
    rollouts_path = NEMO_RL_ROOT / "nemo_rl" / "experience" / "rollouts.py"
    src = rollouts_path.read_text()
    assert "async def calculate_rewards_async(" in src
    assert "async def _await_env_future(" in src
    assert "await calculate_rewards_async(sample_batch, task_to_env)" in src
    assert "asyncio.to_thread(\n            calculate_rewards" not in src

    # Exercise the exact _await_env_future coroutine logic on 96 concurrent awaitables (3x the 32-thread cap).
    import inspect

    async def _await_env_future(future: Any) -> Any:
        if inspect.isawaitable(future):
            return await future
        return await asyncio.to_thread(lambda x: x, future)

    async def _fake_ray_ref(i: int) -> int:
        await asyncio.sleep(0.05)
        return i * 2

    async def _run():
        t0 = time.monotonic()
        res = await asyncio.gather(*(_await_env_future(_fake_ray_ref(i)) for i in range(96)))
        elapsed = time.monotonic() - t0
        return res, elapsed

    res, elapsed = asyncio.run(_run())
    assert res == [i * 2 for i in range(96)]
    # 96 coroutines sleeping 50ms concurrently should finish well under 0.14s (3 batches of 32 threads would be >=0.15s).
    assert elapsed < 0.14, f"Expected concurrent awaiting without 32-thread cap, took {elapsed:.3f}s"


# ===========================================================================
# 2. Patch 0073: Batch-Std GRPO, valid_mask, _rows_to_train, Circuit Breaker
# ===========================================================================


def test_patch0073_batch_std_grpo_preserves_zero_sum_and_hierarchy():
    adv_mod = _import_advantage_estimator()
    cfg = adv_mod.AdvEstimatorConfig(
        normalize_rewards="batch",
        use_leave_one_out_baseline=False,
        zero_verified_circuit_breaker_cap=None,
    )
    est = adv_mod.GRPOAdvantageEstimator(cfg, {})

    # 4 groups x 4 rollouts each:
    # g0: mixed (2 verified=1.0, 2 clean unverified=0.0) -> gap 1.0
    # g1: 0/4 with 1 gibberish (-0.50) and 3 clean (0.0) -> gap 0.50
    # g2: 0/4 with 1 construction (-0.10) and 3 clean (0.0) -> gap 0.10
    # g3: clean 0/4 (all 0.0) -> MUST be exact 0.0 AND participate in sigma_batch!
    prompt_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]).unsqueeze(-1)
    rewards = torch.tensor(
        [
            1.0, 1.0, 0.0, 0.0,
            -0.50, 0.0, 0.0, 0.0,
            -0.10, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 0.0,
        ],
        dtype=torch.float32,
    )
    mask = torch.ones((16, 4), dtype=torch.float32)

    adv = est.compute_advantage(prompt_ids=prompt_ids, rewards=rewards, mask=mask)
    per_seq = adv[:, 0]

    # Exact zero-sum within every group (no second mean subtraction!).
    for g in range(4):
        assert abs(per_seq[4 * g : 4 * g + 4].sum().item()) < 1e-6

    # Clean 0/4 group MUST have exact 0.0 advantage (never shifted positive/negative).
    assert torch.allclose(per_seq[12:16], torch.zeros(4), atol=1e-7)

    # Exact 1.0 : 0.50 : 0.10 reward-gap hierarchy preserved (contrast with per-group std which would blow up g2!).
    gap_g0 = (per_seq[0] - per_seq[2]).item()
    gap_g1 = (per_seq[5] - per_seq[4]).item()
    gap_g2 = (per_seq[9] - per_seq[8]).item()
    assert abs(gap_g1 / gap_g0 - 0.50) < 1e-5
    assert abs(gap_g2 / gap_g0 - 0.10) < 1e-5

    # Verify sigma_batch included g3 (the clean 0/4 group): removing g3 changes sigma_batch.
    adv_no_g3 = est.compute_advantage(prompt_ids=prompt_ids[:12], rewards=rewards[:12], mask=mask[:12])
    assert adv_no_g3[0, 0].item() < per_seq[0].item()


def test_patch0073_valid_mask_excludes_honest_cutoffs_and_zero_nan():
    adv_mod = _import_advantage_estimator()
    cfg = adv_mod.AdvEstimatorConfig(
        normalize_rewards="batch",
        use_leave_one_out_baseline=False,
    )
    est = adv_mod.GRPOAdvantageEstimator(cfg, {})

    # Group 0: 1 verified (1.0), 1 unverified (0.0), 2 masked honest cut-offs (reward=0.0, valid_mask=0).
    # Without valid_mask, mu_g would be 0.25; WITH valid_mask, mu_g MUST be 0.50 and masked rows get adv=0.
    prompt_ids = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]).unsqueeze(-1)
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    valid_mask = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    mask = torch.ones((8, 3), dtype=torch.float32)

    adv = est.compute_advantage(prompt_ids=prompt_ids, rewards=rewards, mask=mask, valid_mask=valid_mask)
    assert not torch.isnan(adv).any()
    assert abs(adv[0, 0].item() + adv[1, 0].item()) < 1e-6  # exact symmetric +/- around mu_g=0.5
    assert torch.allclose(adv[2:, :], torch.zeros((6, 3)), atol=1e-7)

    # Edge case: ALL rows masked -> exact zeros, zero NaN.
    adv_all_masked = est.compute_advantage(
        prompt_ids=prompt_ids, rewards=rewards, mask=mask, valid_mask=torch.zeros(8)
    )
    assert not torch.isnan(adv_all_masked).any()
    assert torch.allclose(adv_all_masked, torch.zeros((8, 3)), atol=1e-7)


def test_patch0073_dormant_circuit_breaker_dormant_and_active():
    adv_mod = _import_advantage_estimator()
    cfg = adv_mod.AdvEstimatorConfig(
        normalize_rewards="batch",
        use_leave_one_out_baseline=False,
        zero_verified_circuit_breaker_cap=0.20,
    )
    est = adv_mod.GRPOAdvantageEstimator(cfg, {})

    # Case A: Healthy step — 0/4 group contributes <= 20% of token-weighted |A| -> DORMANT (scale == 1.0).
    # g0, g1, g2: mixed groups (each 1 verified=1.0, 3 clean=0.0, 10 tokens each)
    # g3: 0/4 group (1 construction=-0.10, 3 clean=0.0, 10 tokens each) -> tiny share ~3.2% << 20%
    prompt_ids = torch.tensor([0]*4 + [1]*4 + [2]*4 + [3]*4).unsqueeze(-1)
    rewards = torch.tensor(
        [1.0, 0.0, 0.0, 0.0] * 3 + [-0.10, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    verified = torch.tensor(
        [1.0, 0.0, 0.0, 0.0] * 3 + [0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
    )
    mask = torch.ones((16, 10), dtype=torch.float32)

    adv_dormant = est.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards,
        mask=mask,
        repeated_batch={"lean_verified": verified},
    )
    m_dormant = est.last_metrics
    assert m_dormant["lean/zero_verified_circuit_breaker_scale"] == pytest.approx(1.0)
    assert m_dormant["lean/zero_verified_penalty_token_grad_share"] < 0.20
    assert abs(
        m_dormant["lean/zero_verified_penalty_token_grad_share"]
        - m_dormant["lean/zero_verified_penalty_token_grad_share_post"]
    ) < 1e-6
    assert m_dormant["lean/train_pass_at_8"] == pytest.approx(0.75)

    # Case B: Unhealthy step — 0/4 groups dominate (> 50% of token-weighted |A|) -> ACTIVE!
    # g0: 1 mixed group (1 verified=1.0, 3 clean=0.0, 10 tokens)
    # g1, g2, g3: three 0/4 groups with heavy gibberish (-0.50) and 40 tokens each -> rho >> 0.20.
    rewards_hi = torch.tensor(
        [1.0, 0.0, 0.0, 0.0] + [-0.50, 0.0, 0.0, 0.0] * 3,
        dtype=torch.float32,
    )
    verified_hi = torch.tensor(
        [1.0, 0.0, 0.0, 0.0] + [0.0, 0.0, 0.0, 0.0] * 3,
        dtype=torch.float32,
    )
    mask_hi = torch.zeros((16, 40), dtype=torch.float32)
    mask_hi[:4, :10] = 1.0
    mask_hi[4:, :40] = 1.0

    # Compare against uncapped estimator to verify mixed group (g0) is 100% UNTOUCHED!
    est_uncapped = adv_mod.GRPOAdvantageEstimator(
        adv_mod.AdvEstimatorConfig(
            normalize_rewards="batch",
            use_leave_one_out_baseline=False,
            zero_verified_circuit_breaker_cap=None,
        ),
        {},
    )
    adv_uncapped = est_uncapped.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards_hi,
        mask=mask_hi,
        repeated_batch={"lean_verified": verified_hi},
    )
    adv_capped = est.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards_hi,
        mask=mask_hi,
        repeated_batch={"lean_verified": verified_hi},
    )
    m_hi = est.last_metrics
    rho_pre = m_hi["lean/zero_verified_penalty_token_grad_share"]
    rho_post = m_hi["lean/zero_verified_penalty_token_grad_share_post"]
    scale = m_hi["lean/zero_verified_circuit_breaker_scale"]
    expected_scale = (0.20 / 0.80) * ((1.0 - rho_pre) / rho_pre)

    assert rho_pre > 0.50
    assert abs(scale - expected_scale) < 1e-5
    assert abs(rho_post - 0.20) < 1e-5
    # Mixed group g0 MUST be bit-identical to uncapped!
    assert torch.allclose(adv_capped[:4], adv_uncapped[:4], atol=1e-7)
    # 0/4 groups MUST be scaled by exact `scale`!
    assert torch.allclose(adv_capped[4:], adv_uncapped[4:] * scale, atol=1e-6)

    # Case C: Zero mixed groups in batch (rho == 1.0) -> scale == 0.0, zero NaN!
    verified_none = torch.zeros(16, dtype=torch.float32)
    adv_zero_mixed = est.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards_hi,
        mask=mask_hi,
        repeated_batch={"lean_verified": verified_none},
    )
    assert not torch.isnan(adv_zero_mixed).any()
    assert est.last_metrics["lean/zero_verified_circuit_breaker_scale"] == pytest.approx(0.0)
    assert torch.allclose(adv_zero_mixed, torch.zeros_like(adv_zero_mixed), atol=1e-7)


def test_patch0073_rows_to_train_respects_valid_mask():
    """Verify Patch 0073's _rows_to_train excludes phantom variance from masked rows."""
    if NEMO_RL_ROOT is None:
        pytest.skip("Patched NeMo-RL root not found")
    grpo_src = (NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "grpo.py").read_text()
    assert "valid_mask: Optional[torch.Tensor] = None" in grpo_src

    # Extract and execute the exact _rows_to_train function from patched grpo.py.
    import ast
    from typing import Optional

    tree = ast.parse(grpo_src)
    fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_rows_to_train")
    ns: dict[str, Any] = {"torch": torch, "Optional": Optional}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "grpo.py", "exec"), ns)
    _rows_to_train = ns["_rows_to_train"]

    # g0: real variance (1.0 vs 0.0, both valid) -> KEPT
    # g1: phantom variance ONLY because row 6 has reward=-0.50 AND valid_mask=0 -> SKIPPED
    prompt_ids = torch.tensor([[0], [0], [0], [0], [1], [1], [1], [1]])
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.50, 0.0])
    valid_mask = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    loss_tokens = torch.ones(8)

    rows = _rows_to_train(rewards, prompt_ids, loss_tokens, multiple=4, valid_mask=valid_mask)
    assert sorted(rows.tolist()) == [0, 1, 2, 3]


# ===========================================================================
# 3. Patch 0074: LeanKiminaEnvironment Parser, Penalties, Overlong Masking
# ===========================================================================


HEADER = "import Mathlib\nopen Real\n"
STMT = "theorem my_thm (n : Nat) : n + 0 = n := by\n  sorry"


def test_patch0074_frame_stripped_and_sequential_generic_fences():
    env = _import_lean_env()

    # Apertus-2 writes `<|out|>reply<|hdr|>```lean4` on a single line without a newline.
    raw = "<|out|>reply<|hdr|>```lean4\ntheorem my_thm (n : Nat) : n + 0 = n := by\n  simp\n```"
    stripped = env.strip_frame_tags_to_newlines(raw)
    blocks, trailing = env.extract_fenced_blocks(stripped)
    assert len(blocks) == 1
    assert blocks[0].lang == "lean4"
    assert blocks[0].closed is True
    assert trailing == ""

    # Earlier non-Lean ```python block MUST NOT break pairing of the final ```lean4 block!
    reply_with_python = (
        "Let me check numerically:\n"
        "```python\nprint(1 + 0)\n```\n"
        "Now the Lean 4 proof:\n"
        "```lean4\n"
        "theorem my_thm (n : Nat) : n + 0 = n := by\n"
        "  simp\n"
        "```  \n"
    )
    blocks, trailing = env.extract_fenced_blocks(reply_with_python)
    assert [b.lang for b in blocks] == ["python", "lean4"]
    assert all(b.closed for b in blocks)
    assert trailing == ""

    ext = env.build_lean4_proof(
        reply=reply_with_python,
        think="simple proof",
        header=HEADER,
        formal_statement=STMT,
        theorem_name="my_thm",
        truncated=False,
        raw_text=reply_with_python,
    )
    assert ext.has_lean_block and ext.has_closed_lean_block
    assert ext.trailing_text == ""
    assert ext.construction_reasons == []


def test_patch0074_comments_let_assign_and_helper_lemmas():
    env = _import_lean_env()

    # Nested comments + `--/` doc-comment closer (observed in rl_data row 0) + `let f : ... :=` (row 1).
    code = (
        "/- outer /- inner -/ outer -/\n"
        "-- line comment with :=\n"
        "/-! doc comment --/\n"
        "theorem tricky (x : Nat) : let f : Nat -> Nat := fun y => y; f x = x := by\n"
        "  rfl\n"
    )
    no_comments = env.strip_lean_comments(code)
    assert "outer" not in no_comments
    assert "line comment" not in no_comments
    assert "doc comment" not in no_comments
    idx = env.find_top_level_assign(no_comments, 0)
    assert idx != -1
    # Must match the theorem's `:= by`, NOT the `let f ... := fun y => y;`!
    assert no_comments[idx:].strip().startswith(":= by")

    # Helper lemma before target theorem is preserved in spliced full_code.
    reply_helper = (
        "```lean4\n"
        "private lemma helper (n : Nat) : n + 0 = n := Nat.add_zero n\n\n"
        "theorem my_thm (n : Nat) : n + 0 = n := by\n"
        "  exact helper n\n"
        "```"
    )
    ext = env.build_lean4_proof(
        reply=reply_helper,
        think="",
        header=HEADER,
        formal_statement=STMT,
        theorem_name="my_thm",
        truncated=False,
        raw_text=reply_helper,
    )
    assert ext.construction_reasons == []
    assert "private lemma helper" in ext.full_code
    assert "exact helper n" in ext.full_code


def test_patch0074_construction_refinements_outline_sorry_and_maxheartbeats():
    env = _import_lean_env()

    # Earlier proof outline block with `sorry` + clean final block with whitelisted
    # `set_option maxHeartbeats` and `set_option maxRecDepth`: MUST NOT trigger Construction!
    reply_ok = (
        "Outline:\n"
        "```lean4\n"
        "theorem my_thm (n : Nat) : n + 0 = n := by\n"
        "  sorry\n"
        "```\n"
        "Complete proof:\n"
        "```lean4\n"
        "set_option maxHeartbeats 400000 in\n"
        "set_option maxRecDepth 2000\n"
        "theorem my_thm (n : Nat) : n + 0 = n := by\n"
        "  simp\n"
        "```"
    )
    ext_ok = env.build_lean4_proof(
        reply=reply_ok,
        think="",
        header=HEADER,
        formal_statement=STMT,
        theorem_name="my_thm",
        truncated=False,
        raw_text=reply_ok,
    )
    assert ext_ok.construction_reasons == []

    # Final block has `sorry` -> Construction fires.
    reply_sorry = "```lean4\ntheorem my_thm (n : Nat) : n + 0 = n := by\n  sorry\n```"
    ext_sorry = env.build_lean4_proof(
        reply=reply_sorry,
        think="",
        header=HEADER,
        formal_statement=STMT,
        theorem_name="my_thm",
        truncated=False,
        raw_text=reply_sorry,
    )
    assert any("sorry" in r for r in ext_sorry.construction_reasons)

    # Non-whitelisted `set_option` -> Construction fires.
    reply_opt = "```lean4\nset_option pp.all true\ntheorem my_thm (n : Nat) : n + 0 = n := by\n  simp\n```"
    ext_opt = env.build_lean4_proof(
        reply=reply_opt,
        think="",
        header=HEADER,
        formal_statement=STMT,
        theorem_name="my_thm",
        truncated=False,
        raw_text=reply_opt,
    )
    assert any("context" in r for r in ext_opt.construction_reasons)


def test_forbidden_constructs_apply_to_the_final_proof():
    env = _import_lean_env()
    clean_proof = "```lean4\ntheorem my_thm (n : Nat) : n + 0 = n := by simp\n```"
    for reply, think in (
        (clean_proof, "Consider the partial sums and use the induction axiom."),
        ("Here are the partial sums.\n" + clean_proof, ""),
        ("```lean4\npartial def draft : Nat := 0\n```\n" + clean_proof, ""),
    ):
        proof = env.build_lean4_proof(
            reply=reply,
            think=think,
            header=HEADER,
            formal_statement=STMT,
            theorem_name="my_thm",
        )
        assert proof.full_code
        assert proof.escape_hatches == []

    restricted = clean_proof.replace(
        "theorem my_thm", "partial def draft : Nat := 0\ntheorem my_thm"
    )
    proof = env.build_lean4_proof(
        reply=restricted,
        think="",
        header=HEADER,
        formal_statement=STMT,
        theorem_name="my_thm",
    )
    assert "partial" in proof.escape_hatches


def test_patch0074_gibberish_and_split_doom_loops():
    env = _import_lean_env()

    # Greek and Lean math unicode symbols are NOT gibberish.
    math_text = "∀ ε > 0, ∃ δ > 0, ∀ x ∈ ℝ, |x - α| < δ → |f x - β| < ε ∧ ∑ i ∈ Finset.range n, i ≤ n^2"
    assert env.count_gibberish_chars(math_text) == 0

    # >= 30 CJK chars IS gibberish.
    cjk_text = "这是一个非常长的中文乱码重复输出测试字符串用于验证惩罚机制是否正确触发"
    assert env.count_gibberish_chars(cjk_text) >= 30

    # All 5 ultra-safe backtested doom-loop rules + 32K cut-off raw_text fallback:
    # 1. tail_exact (min_span=1000, min_copies=3 on truncated)
    tail_exact = "normal prefix " + ("wait let me recheck step alpha beta gamma! " * 30)
    assert "tail_exact" in env.detect_doom_loops(think=tail_exact, reply="", raw_text=tail_exact, truncated=True)

    # 2. tail_near (digit-varying tail repetition, min_span=1000, min_copies=3 on truncated)
    tail_near = "prefix " + "".join(f"trying case {i:02d} again without any progress at all! " for i in range(30))
    assert "tail_near" in env.detect_doom_loops(think=tail_near, reply="", raw_text=tail_near, truncated=True)

    # 3. escaped_verbatim (>= 5 copies spanning >= 4000 chars anywhere; fires on both verified and unverified!)
    unit_850 = ("have h : x = x := rfl -- " + "a" * 820 + "\n")
    esc = "intro\n" + (unit_850 * 6) + "done\n"
    assert "escaped_verbatim" in env.detect_doom_loops(think="", reply=esc, raw_text=esc, truncated=False)

    # 4. lean_deep_indent (>= 60 leading spaces in fenced Lean block) — tested via truncated raw_text fallback!
    deep_raw = "<|out|>reply<|hdr|>```lean4\n" + (" " * 64 + "simp\n")
    assert "lean_deep_indent" in env.detect_doom_loops(think=None, reply=None, raw_text=deep_raw, truncated=True)

    # 5. lean_have_spam (>= 300 `have ` declarations in fenced Lean block)
    have_spam = "```lean4\n" + "\n".join(f"  have h{i} : True := trivial" for i in range(305)) + "\n```"
    assert "lean_have_spam" in env.detect_doom_loops(think="", reply=have_spam, raw_text=have_spam, truncated=False)


def test_patch0074_selective_overlong_masking_and_penalty_matrix():
    env = _import_lean_env()
    cfg = env.PenaltyConfig()

    def _eval(verified, reply, think="", raw_text=None, truncated=False, frame_error=None, kimina_error=False):
        rt = raw_text if raw_text is not None else ((think or "") + (reply or ""))
        ext = env.build_lean4_proof(
            reply=reply,
            think=think,
            header=HEADER,
            formal_statement=STMT,
            theorem_name="my_thm",
            truncated=truncated,
            raw_text=rt,
        )
        return env.evaluate_lean_response(
            verified=verified,
            kimina_error=kimina_error,
            extracted=ext,
            think=think,
            reply=reply,
            claim=None,
            raw_text=rt,
            truncated=truncated,
            frame_error=frame_error,
            cfg=cfg,
        )

    clean_reply = "```lean4\ntheorem my_thm (n : Nat) : n + 0 = n := by\n  simp\n```"

    # 1. Clean verified proof -> +1.0, unmasked.
    out = _eval(True, clean_reply)
    assert out.reward == pytest.approx(1.0)
    assert out.mask_sample is False

    # 2. Verified proof with trailing prose -> 0.85 (No-termination fires on verified).
    out = _eval(True, clean_reply + "\nThus QED!")
    assert out.reward == pytest.approx(0.85)
    assert "no_termination" in out.penalties

    # 3. Honest non-looping 32K cut-off -> Global DAPO Selective Overlong Loss-Masking!
    out = _eval(False, None, think=None, raw_text="<|out|>think<|hdr|>Working through case 1...", truncated=True)
    assert out.mask_sample is True
    assert out.honest_cutoff_masked is True
    assert out.reward == pytest.approx(0.0)

    # 4. Looping 32K cut-off -> NOT masked, charged -0.40 (No-termination -0.15 + Doom-loop -0.25, NOT -0.50!).
    loop_raw = "<|out|>think<|hdr|>" + ("let me retry step one again and again! " * 40)
    out = _eval(False, None, think=None, raw_text=loop_raw, truncated=True)
    assert out.mask_sample is False
    assert out.honest_cutoff_masked is False
    assert out.reward == pytest.approx(-0.40)
    assert set(out.penalties.keys()) == {"no_termination", "doom_loop"}

    # 5. Finished think-only `no_reply` slip (not truncated!) -> NOT masked, charged -0.25 (-0.10 - 0.15).
    out = _eval(False, "", think="I think the proof is by simp.", truncated=False)
    assert out.mask_sample is False
    assert out.reward == pytest.approx(-0.25)
    assert set(out.penalties.keys()) == {"construction", "no_termination"}

    # 6. Escape-hatch 32K cut-off -> NOT masked, charged -0.25 (-0.10 Construction - 0.15 No-termination).
    out = _eval(False, None, think=None, raw_text="<|out|>think<|hdr|>```lean4\npartial def draft : Nat := 0", truncated=True)
    assert out.mask_sample is False
    assert out.reward == pytest.approx(-0.25)
    assert set(out.penalties.keys()) == {"construction", "no_termination"}
    thought = _eval(False, None, think="Consider the partial sums.", truncated=True)
    assert thought.honest_cutoff_masked and thought.mask_sample

    # 7. Gibberish 32K cut-off -> NOT masked, charged -0.65 (-0.15 No-termination - 0.50 Gibberish).
    gib_raw = "<|out|>think<|hdr|>" + "这是一个非常长的中文乱码重复输出测试字符串用于验证惩罚机制是否正确触发"
    out = _eval(False, None, think=None, raw_text=gib_raw, truncated=True)
    assert out.mask_sample is False
    assert out.reward == pytest.approx(-0.65)
    assert set(out.penalties.keys()) == {"no_termination", "gibberish"}

    # 8. Verified proof with `escaped_verbatim` -> 0.90 (-0.10), NOT -0.25; verified with `lean_have_spam` -> 1.0!
    unit_850 = "-- pad " + "x" * 840 + "\n"
    esc_reply = "```lean4\n" + (unit_850 * 6) + "theorem my_thm (n : Nat) : n + 0 = n := by\n  simp\n```"
    out_esc_v = _eval(True, esc_reply)
    assert out_esc_v.reward == pytest.approx(0.90)
    assert out_esc_v.penalties == {"doom_loop": pytest.approx(0.10)}

    have_reply = "```lean4\ntheorem my_thm (n : Nat) : n + 0 = n := by\n" + "\n".join(f"  have h{i} : True := trivial" for i in range(305)) + "\n  simp\n```"
    out_have_v = _eval(True, have_reply)
    assert out_have_v.reward == pytest.approx(1.0)
    assert out_have_v.penalties == {}

    # 9. Infrastructure / Kimina error -> masked, reward 0.0.
    out_err = _eval(False, clean_reply, kimina_error=True)
    assert out_err.mask_sample is True
    assert out_err.kimina_error is True
    assert out_err.reward == pytest.approx(0.0)


def test_patch0074_parse_kimina_verdict():
    env = _import_lean_env()

    # Clean pass
    v, err, status = env.parse_kimina_verdict({"response": {"env": 1, "messages": []}})
    assert (v, err, status) == (True, False, "completed")

    # Sorry warning -> rejected (not infra error)
    v, err, status = env.parse_kimina_verdict(
        {"response": {"env": 1, "messages": [{"severity": "warning", "data": "declaration uses 'sorry'"}]}}
    )
    assert v is False and err is False and "sorry" in status

    # Missing env -> infra error (masked)
    v, err, status = env.parse_kimina_verdict({"response": {}})
    assert v is False and err is True

    # Explicit server error -> infra error
    v, err, status = env.parse_kimina_verdict({"error": "REPL crashed"})
    assert v is False and err is True


@pytest.mark.parametrize(
    ("responses", "expected", "attempts"),
    [
        (["connect", "pass"], (True, False, "completed"), 2),
        (["pool"] * 3, (False, True, "http_timeout"), 3),
        (["read"] * 3, (False, True, "http_timeout"), 3),
        (["write"] * 3, (False, True, "http_timeout"), 3),
        (["header", "pass"], (True, False, "completed"), 2),
        (["header"] * 3, (False, True, "header_timeout"), 3),
        (["candidate"], (False, False, "timeout"), 1),
        (["busy", "pass"], (True, False, "completed"), 2),
        (["unavailable"] * 3, (False, True, "http_503"), 3),
        (["unauthorized"], (False, True, "http_401"), 1),
    ],
)
def test_kimina_retries_infrastructure_only(monkeypatch, responses, expected, attempts):
    env = _import_lean_env()
    backoff = []
    calls = []
    real_sleep = asyncio.sleep

    async def record_sleep(delay):
        if delay:
            backoff.append(delay)
        await real_sleep(0)

    def handle(request):
        outcome = responses[len(calls)]
        calls.append(outcome)
        timeouts = {
            "connect": httpx.ConnectTimeout,
            "pool": httpx.PoolTimeout,
            "read": httpx.ReadTimeout,
            "write": httpx.WriteTimeout,
        }
        if outcome in timeouts:
            raise timeouts[outcome]("timed out", request=request)
        statuses = {"busy": 429, "unavailable": 503, "unauthorized": 401}
        if outcome in statuses:
            return httpx.Response(statuses[outcome])
        verdict = {
            "candidate": {"error": "Lean REPL command timed out in 120.0 seconds"},
            "header": {"error": "Lean REPL header command timed out in 120.0 seconds"},
            "pass": {"response": {"env": 1}},
        }[outcome]
        return httpx.Response(200, json={"results": [verdict]})

    async def check():
        client = env.KiminaLean4Client("http://test.invalid", "", max_retries=3)
        await client.aclose()
        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        try:
            return await client.check("example : True := by trivial")
        finally:
            await client.aclose()

    monkeypatch.setattr(env.asyncio, "sleep", record_sleep)
    assert asyncio.run(check()) == expected
    assert len(calls) == attempts
    assert len(backoff) == attempts - 1


# ===========================================================================
# 4. YAML Config & Gate #3 Analyzer Sanity Checks
# ===========================================================================


def test_yaml_configs_match_design_v3():
    yaml_files = [
        REPO_ROOT / "recipes" / "chonk-sftv03.yaml",
        REPO_ROOT / "recipes" / "sizes" / "chonk-sftv03.yaml",
        REPO_ROOT / "experts" / "lean" / "base.yaml",
        REPO_ROOT / "experts" / "lean" / "dev" / "lean-v3-chonk-sftv03.yaml",
        REPO_ROOT / "experts" / "lean" / "dev" / "gates" / "gate_debug.yaml",
    ]
    loaded = {}
    for p in yaml_files:
        assert p.is_file(), f"Missing {p}"
        loaded[p.name] = yaml.safe_load(p.read_text())

    base = loaded["base.yaml"]
    assert base["recipe"] == "recipes/chonk-sftv03.yaml"
    assert base["size"] == "lite"
    assert base["context"] - base["data"]["max_input_seq_length"] >= 65_536
    assert base["grpo"]["num_prompts_per_step"] == 512
    assert base["grpo"]["num_generations_per_prompt"] == 8
    assert base["grpo"]["max_num_steps"] == 75
    assert base["grpo"]["normalize_rewards"] == "batch"
    assert base["grpo"]["adv_estimator"]["zero_verified_circuit_breaker_cap"] == pytest.approx(0.20)
    assert base["grpo"]["skip_zero_advantage_groups"] is True
    assert base["grpo"]["overlong_filtering"] is False
    assert base["grpo"]["reward_shaping"]["enabled"] is False
    assert base["grpo"]["async_grpo"]["max_trajectory_age_steps"] == 2
    assert base["checkpointing"]["load_replay_buffer"] is False
    assert base["policy"]["train_global_batch_size"] == 4096
    assert base["policy"]["megatron_cfg"]["optimizer"]["lr"] == pytest.approx(1e-5)
    assert base["policy"]["megatron_cfg"]["optimizer"]["min_lr"] == pytest.approx(1e-6)
    assert base["policy"]["megatron_cfg"]["optimizer"]["adam_eps"] == pytest.approx(1e-14)
    assert base["policy"]["megatron_cfg"]["optimizer"]["adam_beta2"] == pytest.approx(0.999)
    assert base["policy"]["megatron_cfg"]["scheduler"]["lr_decay_iters"] == 200
    assert base["policy"]["megatron_cfg"]["scheduler"]["lr_warmup_iters"] == 8
    assert base["policy"]["megatron_cfg"]["scheduler"]["lr_warmup_init"] == pytest.approx(1e-6)
    assert base["env"]["lean_kimina"]["selective_overlong_masking"] is True
    assert base["env"]["lean_kimina"]["construction_weight"] == pytest.approx(0.10)
    assert base["env"]["lean_kimina"]["no_termination_weight"] == pytest.approx(0.15)
    assert base["env"]["lean_kimina"]["gibberish_weight"] == pytest.approx(0.50)
    assert base["env"]["lean_kimina"]["doom_loop_unverified_weight"] == pytest.approx(0.25)
    assert base["env"]["lean_kimina"]["doom_loop_verified_weight"] == pytest.approx(0.10)

    gate = loaded["gate_debug.yaml"]
    assert gate["job_time"] == "04:00:00"
    assert gate["grpo"]["num_prompts_per_step"] == 512
    assert gate["grpo"]["num_generations_per_prompt"] == 8
    assert gate["grpo"]["max_num_steps"] == 3
    assert gate["grpo"]["val_at_start"] is True
    assert gate["policy"]["train_global_batch_size"] == 4096
    assert gate["policy"]["megatron_cfg"]["scheduler"]["lr_warmup_iters"] == 0


def test_gate3_analyzer_script(tmp_path: Path, capsys):
    analyzer_path = REPO_ROOT / "experts" / "lean" / "scripts" / "gates" / "analyze_gate3.py"
    mod = _load_module_from_file("analyze_gate3", analyzer_path)

    rows = [
        {"valid_toks": 4000, "gen_kl_error": 0.001, "is_p99": 1.12, "is_oob_05_20": 0.002, "is_gt2": 0.001, "is_lt05": 0.001},
        {"valid_toks": 12000, "gen_kl_error": 0.002, "is_p99": 1.35, "is_oob_05_20": 0.006, "is_gt2": 0.003, "is_lt05": 0.003},
        {"valid_toks": 28000, "gen_kl_error": 0.003, "is_p99": 1.50, "is_oob_05_20": 0.009, "is_gt2": 0.005, "is_lt05": 0.004},
        {"valid_toks": 32768, "gen_kl_error": 0.004, "is_p99": 1.55, "is_oob_05_20": 0.010, "is_gt2": 0.005, "is_lt05": 0.005},
        {"valid_toks": 65536, "gen_kl_error": 0.005, "is_p99": 1.60, "is_oob_05_20": 0.012, "is_gt2": 0.006, "is_lt05": 0.006},
    ]
    diag_file = tmp_path / "rank_0.jsonl"
    diag_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    old_argv = sys.argv
    try:
        sys.argv = [
            "analyze_gate3.py",
            str(tmp_path),
            "--t-gen",
            "2400",
            "--t-train",
            "900",
            "--t-refit",
            "45",
            "--t-val",
            "700",
        ]
        mod.main()
    finally:
        sys.argv = old_argv

    out = capsys.readouterr().out
    assert "Loaded 5 sequence diagnostics from 1 ranks" in out
    for label in ("<8K", "8K-16K", "16K-32K", "32K-64K", "64K+"):
        assert any(line.split()[:2] == [label, "1"] for line in out.splitlines())
    assert any(line.split()[:2] == ["ALL", "5"] for line in out.splitlines())
    assert "CHEAP saves node-hours" in out

    # Unit-verify node-tier break-even math: gen-bound -> cheap saves node-hours; train-bound -> lite wins.
    gen_bound = mod.compare_node_tiers(t_gen_lite=2400.0, t_train_lite=900.0, t_refit=45.0, t_val_lite=700.0)
    assert gen_bound["cheap_saves_node_hours"] is True
    assert gen_bound["speedup"] > 1.8
    assert gen_bound["queue_wait_break_even_hours"] > 20.0

    train_bound = mod.compare_node_tiers(t_gen_lite=900.0, t_train_lite=1200.0, t_refit=45.0, t_val_lite=0.0)
    assert train_bound["cheap_saves_node_hours"] is False
    assert train_bound["speedup"] == pytest.approx(1.0, abs=0.02)


def test_kimina_pin_preserves_repl_tag_override():
    import subprocess

    pin_path = REPO_ROOT / "experts" / "lean" / "scripts" / "kimina" / "pin"
    out_default = subprocess.check_output(
        ["bash", "-c", f'unset REPL_TAG; source "{pin_path}"; printf "%s" "$REPL_TAG"'],
        text=True,
    )
    assert out_default == "v4.34.0"

    out_override = subprocess.check_output(
        ["bash", "-c", f'export REPL_TAG=v4.36.0; source "{pin_path}"; printf "%s" "$REPL_TAG"'],
        text=True,
    )
    assert out_override == "v4.36.0"


# ===========================================================================
# 5. Tier 1 Diversity & Entropy Mechanism Logging Additions (M1-M13)
# ===========================================================================


def test_tier1_patch0073_entropy_finalization_and_passk_metrics():
    """Verify M1-M4 exact global entropy finalization and M5-M6 pass@k / active-group metrics."""
    adv_mod = _import_advantage_estimator()
    cfg = adv_mod.AdvEstimatorConfig(
        normalize_rewards="batch",
        use_leave_one_out_baseline=False,
        zero_verified_circuit_breaker_cap=0.20,
    )
    est = adv_mod.GRPOAdvantageEstimator(cfg, {})

    # 4 groups x 8 rollouts:
    # g0: 4/8 verified (mixed & intermediate) -> p=0.5, pass@1=0.5, pass@2=1-C(4,2)/C(8,2)=1-6/28=11/14
    # g1: 8/8 verified (saturated) -> p=1.0, active=False
    # g2: 1/8 verified (mixed, not in 2..6 intermediate) -> p=0.125
    # g3: 0/8 verified (unsolved) -> p=0.0
    prompt_ids = torch.tensor([0]*8 + [1]*8 + [2]*8 + [3]*8).unsqueeze(-1)
    verif_list = [1]*4 + [0]*4 + [1]*8 + [1] + [0]*7 + [0]*8
    rewards = torch.tensor(verif_list, dtype=torch.float32)
    verified = torch.tensor(verif_list, dtype=torch.float32)
    mask = torch.ones((32, 8), dtype=torch.float32)

    est.compute_advantage(
        prompt_ids=prompt_ids,
        rewards=rewards,
        mask=mask,
        repeated_batch={"lean_verified": verified},
    )
    m = est.last_metrics
    assert m["lean/active_verified_prompt_count"] == pytest.approx(2.0)  # g0, g2
    assert m["lean/active_verified_group_frac"] == pytest.approx(0.50)
    assert m["lean/intermediate_difficulty_frac"] == pytest.approx(0.25)  # g0 only
    assert m["lean/train_pass_at_8"] == pytest.approx(0.75)  # g0, g1, g2
    assert m["lean/train_pass_at_1"] == pytest.approx((0.5 + 1.0 + 0.125 + 0.0) / 4.0)
    assert m["lean/train_pass_at_2"] > m["lean/train_pass_at_1"]
    assert m["lean/train_pass_at_4"] > m["lean/train_pass_at_2"]
    assert m["lean/train_pass8_minus_pass1"] == pytest.approx(
        m["lean/train_pass_at_8"] - m["lean/train_pass_at_1"]
    )
    assert m["lean/train_cond_pass_rate_given_solved"] == pytest.approx((0.5 + 1.0 + 0.125) / 3.0)
    assert m["lean/expected_active_prompts_u8"] > 1.0

    # Verify M1-M4 exact multi-microbatch global covariance & pos/neg NLL finalization in grpo.py
    grpo_src = (NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "grpo.py").read_text()
    lf_src = (NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "loss" / "loss_functions.py").read_text()
    for key in (
        "is_oob_ratio_icepop_05_20",
        "entropy/mc_nll_unweighted",
        "entropy/low_entropy_tok_frac",
        "entropy/high_cov_tok_frac",
        "_ent_adv_mean",
        "_ent_lp_adv_mean",
        "_ent_pos_nll_contrib",
        "_ent_pos_tok_frac",
        "_ent_neg_nll_contrib",
        "_ent_neg_tok_frac",
    ):
        assert f'"{key}": MetricNormalizer.TOKENS' in lf_src

    import ast

    tree = ast.parse(grpo_src)
    fn_node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_finalize_entropy_metrics"
    )
    ns: dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "grpo.py", "exec"), ns)
    _finalize_entropy_metrics = ns["_finalize_entropy_metrics"]

    # 4 tokens across 2 microbatches: lp=[-0.1, -0.3, -1.0, -2.0], adv=[+1.0, +1.0, -1.0, -1.0]
    lps = [-0.1, -0.3, -1.0, -2.0]
    advs = [1.0, 1.0, -1.0, -1.0]
    n_tok = 4.0
    agg = {
        "entropy/mc_nll_unweighted": sum(-x for x in lps) / n_tok,
        "_ent_adv_mean": sum(advs) / n_tok,
        "_ent_lp_adv_mean": sum(x * a for x, a in zip(lps, advs)) / n_tok,
        "_ent_pos_nll_contrib": sum(-x for x, a in zip(lps, advs) if a > 0) / n_tok,
        "_ent_pos_tok_frac": sum(1.0 for a in advs if a > 0) / n_tok,
        "_ent_neg_nll_contrib": sum(-x for x, a in zip(lps, advs) if a < 0) / n_tok,
        "_ent_neg_tok_frac": sum(1.0 for a in advs if a < 0) / n_tok,
    }
    _finalize_entropy_metrics(agg)
    assert "_ent_adv_mean" not in agg  # temp keys cleanly popped
    assert agg["entropy/mc_nll_pos_adv"] == pytest.approx(0.20)
    assert agg["entropy/mc_nll_neg_adv"] == pytest.approx(1.50)
    assert agg["entropy/neg_minus_pos_nll_gap"] == pytest.approx(1.30)
    expected_cov = sum(x * a for x, a in zip(lps, advs)) / n_tok - (sum(lps) / n_tok) * (
        sum(advs) / n_tok
    )
    assert agg["entropy/logprob_adv_cov"] == pytest.approx(expected_cov)


def test_tier1_patch0074_stratum_tactics_and_subreason_fix():
    """Verify M7 stratum classification, M8 tactic analysis, and Patch 0074 explicit 0.0/1.0 sub-reasons."""
    env = _import_lean_env()

    # M7: stratum classification
    assert env.classify_theorem_stratum("OMR_problem_12345") == "omr"
    assert env.classify_theorem_stratum("lean_workbook_plus_999") == "workbook_plus"
    assert env.classify_theorem_stratum("lean_workbook_123") == "workbook"
    assert env.classify_theorem_stratum("mathd_algebra_142") == "mathd_algebra_nt"
    assert env.classify_theorem_stratum("exercise_1_1") == "theorem_exercise"
    assert env.classify_theorem_stratum("custom_lemma") == "other"

    # M8: tactic classification
    hammer_code = "theorem t (n : Nat) : n + 0 = n := by\n  omega\n"
    h_info = env.analyze_lean_tactics(hammer_code)
    assert h_info["hammer_only"] is True
    assert h_info["uses_structured"] is False
    assert h_info["unique_tactics_count"] == 1
    assert h_info["proof_lines"] >= 1

    struct_code = (
        "theorem t (n : Nat) : n + 0 = n := by\n"
        "  induction n with\n"
        "  | zero => rfl\n"
        "  | succ k ih =>\n"
        "    have h : k + 0 = k := ih\n"
        "    omega\n"
    )
    s_info = env.analyze_lean_tactics(struct_code)
    assert s_info["hammer_only"] is False
    assert s_info["uses_structured"] is True
    assert s_info["unique_tactics_count"] >= 3
    assert s_info["proof_lines"] >= 5

    # Sub-reason 0.0/1.0 fix + M7/M8 emitted cleanly by _grade_one
    assert "sorry_or_admit_in_final" in env.KNOWN_CONSTRUCTION_REASONS
    assert "tail_exact" in env.KNOWN_DOOM_LOOP_REASONS

    # Exercise global_post_process_and_metrics paired val_pass_at_2 (online M13)
    inst = env.LeanKiminaEnvironment.__new__(env.LeanKiminaEnvironment)
    batch = {
        "rewards": torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        "lean_verified": torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0]),
        "is_end": torch.ones(6),
        "generation_lengths": torch.tensor([100] * 6),
        "prompt_lengths": torch.tensor([20] * 6),
        "text": ["p0", "p0", "p1", "p1", "p2", "p2"],
        "extra_env_info": [
            {"uuid": "u0"}, {"uuid": "u0"},
            {"uuid": "u1"}, {"uuid": "u1"},
            {"uuid": "u2"}, {"uuid": "u2"},
        ],
    }
    _, val_m = inst.global_post_process_and_metrics(batch)
    # 2 of 3 unique problems solved (u0, u1); 1 of 2 solved pairs had full agreement (u1)
    assert val_m["lean/val_pass_at_2"] == pytest.approx(2.0 / 3.0)
    assert val_m["lean/val_pair_verified_agreement"] == pytest.approx(0.5)


def test_tier1_monitor_diversity_script(tmp_path: Path):
    """Verify M9-M12 Vendi Score, think Distinct-4, tactic entropy, and Epoch-2 revisit tracking."""
    import numpy as np

    mon_path = REPO_ROOT / "experts" / "lean" / "scripts" / "monitor_diversity.py"
    mod = _load_module_from_file("monitor_diversity", mon_path)

    # Exact Vendi Score boundary properties: identical => 1.0, orthogonal => n.
    v_same = mod.vendi_score_from_vectors([np.array([1.0, 0.0, 0.0])] * 4)
    assert v_same == pytest.approx(1.0, abs=1e-5)
    v_orth = mod.vendi_score_from_vectors(
        [np.eye(4)[i] for i in range(4)]
    )
    assert v_orth == pytest.approx(4.0, abs=1e-5)

    # Build 2 steps: Step 1 (diverse) -> Step 2 (revisited prompt_idx=0 with identical collapsed proofs)
    mon = mod.DiversityMonitor()
    step1_rows = [
        {
            "prompt_group": 0,
            "prompt_idx": 100,
            "rewards": 1.0,
            "sample_loss_mask": 1.0,
            "content": "<|out|>think<|hdr|>Try induction on natural numbers with base case zero.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem t : True := by\n  induction n\n  have h := rfl\n  omega\n```",
        },
        {
            "prompt_group": 0,
            "prompt_idx": 100,
            "rewards": 1.0,
            "sample_loss_mask": 1.0,
            "content": "<|out|>think<|hdr|>Use algebraic ring simplification and linear arithmetic directly.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem t : True := by\n  ring_nf\n  linarith\n```",
        },
        {
            "prompt_group": 1,
            "prompt_idx": 101,
            "rewards": 0.0,
            "sample_loss_mask": 1.0,
            "content": "<|out|>think<|hdr|>Consider contradiction assuming the negation holds here.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem s : True := by\n  by_contra h\n  aesop\n```",
        },
        {
            "prompt_group": 1,
            "prompt_idx": 101,
            "rewards": 0.0,
            "sample_loss_mask": 1.0,
            "content": "<|out|>think<|hdr|>Split into cases and apply norm_num for arithmetic.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem s : True := by\n  cases x\n  norm_num\n```",
        },
    ]
    m1, _ = mon.process_rows(step1_rows, step=1)
    assert m1["diversity/within_group_proof_vendi"] > 1.8
    assert m1["diversity/within_group_verified_proof_vendi"] > 1.8
    assert m1["diversity/within_group_think_vendi"] > 1.8
    assert m1["diversity/within_group_think_distinct4"] > 0.8
    assert m1["diversity/batch_tactic_eff_count"] > 3.5
    assert m1["memorization/revisited_prompt_frac"] == pytest.approx(0.0)

    # Step 2: prompt_idx=100 revisited with IDENTICAL proof (memorized!) + fresh prompt_idx=200 (0/2)
    step2_rows = [
        dict(step1_rows[0], prompt_group=0),
        dict(step1_rows[0], prompt_group=0),  # exact duplicate of prior proof & think!
        {
            "prompt_group": 1,
            "prompt_idx": 200,
            "rewards": 0.0,
            "sample_loss_mask": 1.0,
            "content": "<|out|>think<|hdr|>Fresh unseen problem attempt one.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem u : True := by\n  simp\n```",
        },
        {
            "prompt_group": 1,
            "prompt_idx": 200,
            "rewards": 0.0,
            "sample_loss_mask": 1.0,
            "content": "<|out|>think<|hdr|>Fresh unseen problem attempt two.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem u : True := by\n  simp\n```",
        },
    ]
    m2, alarms2 = mon.process_rows(step2_rows, step=2)
    assert m2["diversity/within_group_proof_vendi"] == pytest.approx(1.0, abs=1e-4)
    assert m2["memorization/revisited_prompt_frac"] == pytest.approx(0.5)
    assert m2["memorization/revisited_vs_fresh_pass_gap"] == pytest.approx(1.0)
    assert m2["memorization/exact_proof_hash_repeat_rate"] == pytest.approx(1.0)
    assert any("M9_PROOF_VENDI_LOW" in a for a in alarms2)
    assert any("M12_REVISIT_PASS_GAP" in a for a in alarms2)
    assert any("M12_PROOF_HASH_REPEAT" in a for a in alarms2)

    # Verify list[str] with trailing env observation ("completed" / "compile_error") is skipped cleanly
    row_flat = {
        "content": [
            "system prompt",
            "user theorem prompt",
            "<|out|>think<|hdr|>reasoning<|/out|><|out|>reply<|hdr|>```lean4\ntheorem t : True := by omega\n```",
            "completed",
        ]
    }
    extracted_txt = mod.extract_assistant_text(row_flat)
    assert "omega" in extracted_txt and extracted_txt != "completed"


def test_tier1_patch0073_wandb_wired_diversity_and_val_pass2():
    """Verify M9-M12 (diversity_metrics.py) and Online M13 (_compute_val_paired_pass_metrics) are wired into grpo.py W&B logging."""
    if NEMO_RL_ROOT is None:
        pytest.skip("Patched NeMo-RL root not found")

    # 1. Load nemo_rl/algorithms/diversity_metrics.py directly from patched NeMo-RL
    dm_path = NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "diversity_metrics.py"
    assert dm_path.is_file(), f"Missing {dm_path}"
    dm = _load_module_from_file("nemo_rl.algorithms.diversity_metrics", dm_path)

    mon = dm.DiversityMonitor()
    contents = [
        [
            "sys",
            "user p0",
            "<|out|>think<|hdr|>Use induction with base zero and inductive step.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem t : True := by\n  induction n\n  have h := rfl\n  omega\n```",
            "completed",
        ],
        [
            "sys",
            "user p0",
            "<|out|>think<|hdr|>Apply ring normalization and linear arithmetic directly.<|/out|><|out|>reply<|hdr|>```lean4\ntheorem t : True := by\n  ring_nf\n  linarith\n```",
            "completed",
        ],
    ]
    roles = [["system", "user", "assistant", "environment"]] * 2
    m1, alarms1 = mon.process_batch(
        contents=contents,
        roles=roles,
        rewards=[1.0, 1.0],
        sample_loss_mask=[1.0, 1.0],
        prompt_groups=[0, 0],
        prompt_idxs=[42, 42],
        lean_verified=[1.0, 1.0],
        step=1,
    )
    assert not alarms1
    assert m1["diversity/within_group_proof_vendi"] > 1.8
    assert m1["diversity/within_group_verified_proof_vendi"] > 1.8
    assert m1["diversity/within_group_think_vendi"] > 1.8
    assert m1["diversity/batch_tactic_eff_count"] >= 4.0
    assert m1["memorization/revisited_prompt_frac"] == pytest.approx(0.0)

    # Step 2: revisit prompt_idx=42 with identical collapsed proof -> repeat rate == 1.0
    m2, alarms2 = mon.process_batch(
        contents=[contents[0], contents[0]],
        roles=None,  # also test role-less env-obs skipping!
        rewards=[1.0, 1.0],
        sample_loss_mask=[1.0, 1.0],
        prompt_groups=[0, 0],
        prompt_idxs=[42, 42],
        lean_verified=[1.0, 1.0],
        step=2,
    )
    assert m2["diversity/within_group_proof_vendi"] == pytest.approx(1.0, abs=1e-4)
    assert m2["memorization/revisited_prompt_frac"] == pytest.approx(1.0)
    assert m2["memorization/exact_proof_hash_repeat_rate"] == pytest.approx(1.0)
    assert any("M12_PROOF_HASH_REPEAT" in a for a in alarms2)

    # 2. Extract and execute _compute_val_paired_pass_metrics from patched grpo.py
    grpo_src = (NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "grpo.py").read_text()
    import ast

    tree = ast.parse(grpo_src)
    fn_node = next(
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_compute_val_paired_pass_metrics"
    )
    ns: dict[str, Any] = {"Any": Any}
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), "grpo.py", "exec"), ns)
    _compute_val_paired_pass_metrics = ns["_compute_val_paired_pass_metrics"]

    all_msgs = [
        [{"role": "user", "content": "prob_A"}, {"role": "assistant", "content": "a1"}],
        [{"role": "user", "content": "prob_A"}, {"role": "assistant", "content": "a2"}],
        [{"role": "user", "content": "prob_B"}, {"role": "assistant", "content": "b1"}],
        [{"role": "user", "content": "prob_B"}, {"role": "assistant", "content": "b2"}],
        [{"role": "user", "content": "prob_C"}, {"role": "assistant", "content": "c1"}],
        [{"role": "user", "content": "prob_C"}, {"role": "assistant", "content": "c2"}],
    ]
    rewards = [0.85, -0.25, 1.0, 1.0, 0.0, -0.40]
    fms = [
        {"lean/verified_rate": 1.0},
        {"lean/verified_rate": 0.0},
        {"lean/verified_rate": 1.0},
        {"lean/verified_rate": 1.0},
        {"lean/verified_rate": 0.0},
        {"lean/verified_rate": 0.0},
    ]
    vm = _compute_val_paired_pass_metrics(all_msgs, rewards, fms)
    assert vm["lean/val_pass_at_2"] == pytest.approx(2.0 / 3.0)
    assert vm["lean/val_pair_verified_agreement"] == pytest.approx(0.5)

    # 3. Verify W&B ordering invariants in grpo.py (metrics updated BEFORE logger.log_metrics!)
    assert grpo_src.count("diversity_monitor.process_batch(") == 2
    assert "_compute_val_paired_pass_metrics(" in grpo_src
    async_div_pos = grpo_src.rfind("diversity_monitor.process_batch(")
    async_log_pos = grpo_src.rfind('logger.log_metrics(metrics, step + 1, prefix="train")')
    assert 0 < async_div_pos < async_log_pos
    sync_div_pos = grpo_src.find("diversity_monitor.process_batch(")
    sync_log_pos = grpo_src.find('logger.log_metrics(metrics, total_steps + 1, prefix="train")')
    assert 0 < sync_div_pos < sync_log_pos


def test_kimina_multi_endpoint_load_balancing_and_failover(monkeypatch):
    env = _import_lean_env()
    real_sleep = asyncio.sleep

    async def fast_sleep(_delay):
        await real_sleep(0)

    monkeypatch.setattr(env.asyncio, "sleep", fast_sleep)

    # 1. URL parsing strips trailing slashes and stray Hydra quotes
    raw_pool = "'http://n1:1120/, http://n2:1120, http://n3:1120/, http://n4:1120'"
    c = env.KiminaLean4Client(raw_pool, "secret", max_inflight=96, max_retries=3)
    assert c.urls == [
        "http://n1:1120",
        "http://n2:1120",
        "http://n3:1120",
        "http://n4:1120",
    ]
    assert len(c._sems) == 4
    asyncio.run(c.aclose())

    # 2. Concurrent requests spread evenly across all 4 endpoints
    hits_by_host: dict[str, int] = {}

    async def balanced_run():
        client = env.KiminaLean4Client(
            "http://n1:1120,http://n2:1120,http://n3:1120,http://n4:1120",
            "tok",
            max_inflight=8,
            max_retries=3,
        )
        await client.aclose()

        def handle_ok(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            hits_by_host[host] = hits_by_host.get(host, 0) + 1
            return httpx.Response(200, json={"results": [{"response": {"env": 1}}]})

        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle_ok))
        try:
            res = await asyncio.gather(
                *(client.check(f"example : {i} = {i} := rfl", str(i)) for i in range(8))
            )
            return res
        finally:
            await client.aclose()

    results = asyncio.run(balanced_run())
    assert all(r == (True, False, "completed") for r in results)
    assert hits_by_host == {"n1": 2, "n2": 2, "n3": 2, "n4": 2}

    # 3. Failover: n1 returns 503, n2 times out -> fails over to healthy n3 on attempt 3
    visited: list[str] = []

    async def failover_run():
        client = env.KiminaLean4Client(
            "http://n1:1120,http://n2:1120,http://n3:1120",
            "tok",
            max_inflight=6,
            max_retries=3,
        )
        await client.aclose()

        def handle_failover(request: httpx.Request) -> httpx.Response:
            host = request.url.host
            visited.append(host)
            if host == "n1":
                return httpx.Response(503)
            if host == "n2":
                raise httpx.ConnectTimeout("down", request=request)
            return httpx.Response(200, json={"results": [{"response": {"env": 1}}]})

        client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle_failover))
        try:
            return await client.check("example : True := trivial")
        finally:
            await client.aclose()

    assert asyncio.run(failover_run()) == (True, False, "completed")
    assert visited == ["n1", "n2", "n3"]


def test_multikimina_ray_sub_and_shell_scripts():
    import subprocess

    patch_file = (
        REPO_ROOT
        / "backends"
        / "nemo-rl"
        / "patches"
        / "ray-sub"
        / "0003-ray.sub-KIMINA_EXCLUDE_TRAIN_NODES-omits-off_head.patch"
    )
    assert patch_file.is_file()
    patch_txt = patch_file.read_text()
    assert "KIMINA_EXCLUDE_TRAIN_NODES" in patch_txt
    assert '"off_head"' in patch_txt

    kimina_dir = REPO_ROOT / "experts" / "lean" / "scripts" / "kimina"
    for script in ("in_job.sbatch", "endpoint.sh", "run_native_v436.sh"):
        p = kimina_dir / script
        res = subprocess.run(["bash", "-n", str(p)], capture_output=True, text=True)
        assert res.returncode == 0, f"{script} syntax error: {res.stderr}"

    launcher = (kimina_dir / "run_native_v436.sh").read_text()
    assert "KIMINA_SERVERS:-4" in launcher
    assert "KIMINA_REPLS:-24" in launcher
    # Hydra-safe quoting around $(... endpoint.sh url) so commas never trigger ChoiceSweep
    assert """kimina_url=\\"'\\$(""" in launcher


def test_patch0077_m12_prompt_hash_revisit_tracking():
    dm = _load_module_from_file(
        "diversity_metrics_p77",
        NEMO_RL_ROOT / "nemo_rl" / "algorithms" / "diversity_metrics.py",
    )
    mon = dm.DiversityMonitor()

    def row(prompt: str, proof: str):
        return [prompt, f"<|out|>think<|hdr|>plan<|/out|><|out|>reply<|hdr|>```lean4\ntheorem t : True := by\n  {proof}\n```<|/out|><|wait|>", "completed"]

    # Step 1: fresh prompts A, B
    m1, _ = mon.process_batch(
        contents=[row("Complete P_A", "trivial"), row("Complete P_A", "simp"), row("Complete P_B", "trivial"), row("Complete P_B", "simp")],
        rewards=[1.0, 0.0, 1.0, 0.0],
        sample_loss_mask=[1.0, 1.0, 1.0, 1.0],
        prompt_idxs=None,
        lean_verified=[1.0, 0.0, 1.0, 0.0],
        num_generations_per_prompt=2,
        step=1,
    )
    assert m1["memorization/revisited_prompt_frac"] == pytest.approx(0.0)

    # Step 2: fresh prompts C, D -> MUST stay 0.0 (not 1.0 from within-batch idx!)
    m2, _ = mon.process_batch(
        contents=[row("Complete P_C", "trivial"), row("Complete P_C", "simp"), row("Complete P_D", "trivial"), row("Complete P_D", "simp")],
        rewards=[1.0, 0.0, 1.0, 0.0],
        sample_loss_mask=[1.0, 1.0, 1.0, 1.0],
        prompt_idxs=None,
        lean_verified=[1.0, 0.0, 1.0, 0.0],
        num_generations_per_prompt=2,
        step=2,
    )
    assert m2["memorization/revisited_prompt_frac"] == pytest.approx(0.0)

    # Step 3: revisit P_A with exact same verified proof + fresh P_E -> 0.5 revisited, 1.0 hash repeat
    m3, _ = mon.process_batch(
        contents=[row("Complete P_A", "trivial"), row("Complete P_A", "trivial"), row("Complete P_E", "trivial"), row("Complete P_E", "simp")],
        rewards=[1.0, 1.0, 1.0, 0.0],
        sample_loss_mask=[1.0, 1.0, 1.0, 1.0],
        prompt_idxs=None,
        lean_verified=[1.0, 1.0, 1.0, 0.0],
        num_generations_per_prompt=2,
        step=3,
    )
    assert m3["memorization/revisited_prompt_frac"] == pytest.approx(0.5)
    assert m3["memorization/exact_proof_hash_repeat_rate"] == pytest.approx(1.0)


