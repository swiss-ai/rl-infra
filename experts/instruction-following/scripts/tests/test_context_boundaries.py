# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise IFGym context boundary methods without importing the Gym runtime."""

from __future__ import annotations

import ast
import asyncio
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock


ROOT = Path(__file__).resolve().parents[5]
GYM_ROOT = ROOT / "Gym"


def _compile(nodes: list[ast.stmt], filename: str) -> object:
    future_annotations = ast.ImportFrom(
        module="__future__", names=[ast.alias(name="annotations")], level=0
    )
    module = ast.fix_missing_locations(ast.Module(body=[future_annotations, *nodes], type_ignores=[]))
    return compile(module, filename, "exec")


def _class_method(path: Path, class_name: str, method_name: str) -> ast.AsyncFunctionDef:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    class_node = next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    return next(
        node
        for node in class_node.body
        if isinstance(node, ast.AsyncFunctionDef) and node.name == method_name
    )


class _Episode:
    def __init__(self, *, rewards: list[float] | None = None, details: list[dict] | None = None):
        self.sample_id = "sample"
        self.rewards = rewards or []
        self.details = details or []
        self.calls: list[str] = []
        self.turns = [{}]
        self.index = 0

    def step(self, response: str, judge_results=None) -> tuple[None, float, bool, dict]:
        self.calls.append(response)
        return None, 1.0, True, {"turn_rewards": [*self.rewards, 1.0]}


def _extract_text(action: SimpleNamespace) -> str:
    return "".join(item.content for item in action.output)


def _action(
    *,
    status: str = "incomplete",
    reason: str | None = "max_output_tokens",
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    metadata: dict | None = None,
    text: str = "answer",
) -> SimpleNamespace:
    usage = None
    if output_tokens is not None:
        usage = SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
    details = SimpleNamespace(reason=reason) if reason is not None else None
    output = [] if not text else [SimpleNamespace(content=text)]
    return SimpleNamespace(
        status=status,
        incomplete_details=details,
        usage=usage,
        metadata=metadata,
        output=output,
    )


class _Response:
    def __init__(self, output: list[dict]):
        self.output = output

    def model_copy(self, *, update: dict) -> _Response:
        return _Response(update.get("output", self.output))


class _Rollout:
    def __init__(self, info: dict, output: list[dict]):
        self.info = info
        self.response = _Response(output)
        self.reward = 0.0
        self.instance_config: dict = {}
        self.mask_sample = False

    def model_copy(self, *, update: dict) -> _Rollout:
        copied = deepcopy(self)
        for key, value in update.items():
            setattr(copied, key, value)
        return copied


class _GymnasiumAgent:
    async def run(self, request: object, body: object) -> _Rollout:
        return self.result


def _load_server_step():
    path = GYM_ROOT / "resources_servers/ifgym/app.py"
    step = _class_method(path, "IFGymServer", "_step_unlocked")
    namespace = {
        "MAX_SEQUENCE_LENGTH": 32_768,
        "CONTEXT_WINDOW_EXCEEDED_METADATA_KEY": "nemo_gym_context_window_exceeded",
        "extract_text": _extract_text,
    }
    exec(_compile([step], str(path)), namespace)
    return namespace["_step_unlocked"]


def _load_ifgym_agent():
    path = GYM_ROOT / "responses_api_agents/ifgym_agent/app.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    helper = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "_discard_context_exhausted_turn"
    )
    run = _class_method(path, "IFGymAgent", "run")
    agent_class = ast.ClassDef(
        name="IFGymAgent",
        bases=[ast.Name(id="GymnasiumAgent", ctx=ast.Load())],
        keywords=[],
        body=[run],
        decorator_list=[],
    )
    namespace = {"GymnasiumAgent": _GymnasiumAgent}
    exec(_compile([helper, agent_class], str(path)), namespace)
    return namespace["IFGymAgent"]


class ContextBoundaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server_step = _load_server_step()
        cls.agent_type = _load_ifgym_agent()

    def _step(self, action: SimpleNamespace, episode: _Episode | None = None, *, max_total: int = 32_768):
        episode = episode or _Episode(rewards=[0.5], details=[{"turn_idx": 1}])
        server = SimpleNamespace(
            config=SimpleNamespace(max_total_sequence_length=max_total),
            session_state={"session": episode},
            _session_epochs={},
            _score_semantic_constraints=AsyncMock(return_value={}),
        )
        result = asyncio.run(type(self).server_step(server, action, {}, "session", episode, 0))
        return episode, result

    def test_8192_generation_cap_keeps_scored_turn_and_ends_episode(self):
        episode, result = self._step(
            _action(input_tokens=122_879, output_tokens=8_192), max_total=131_072
        )
        observation, reward, _, truncated, info = result
        self.assertIsNone(observation)
        self.assertEqual(reward, 1.0)
        self.assertTrue(truncated)
        self.assertEqual(info["turn_rewards"], [0.5, 1.0])
        self.assertEqual(info["truncation_reason"], "max_output_tokens")
        self.assertEqual(episode.calls, ["answer"])

    def test_131072_context_cap_keeps_only_completed_prefix(self):
        episode, result = self._step(
            _action(input_tokens=122_880, output_tokens=8_192), max_total=131_072
        )
        observation, reward, terminated, truncated, info = result
        self.assertIsNone(observation)
        self.assertEqual(reward, 0.0)
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["turn_rewards"], [0.5])
        self.assertEqual(info["truncation_reason"], "context_exhausted")
        self.assertEqual(episode.calls, [])

    def test_prompt_filling_131072_context_does_not_score_another_turn(self):
        episode, result = self._step(
            _action(input_tokens=131_072, output_tokens=0, text=""), max_total=131_072
        )
        self.assertIsNone(result[0])
        self.assertTrue(result[3])
        self.assertEqual(result[4]["turn_rewards"], [0.5])
        self.assertEqual(episode.calls, [])

    def _run_agent(self, info: dict, output: list[dict]) -> _Rollout:
        agent = self.agent_type()
        agent.result = _Rollout(info, output)
        return asyncio.run(agent.run(None, None))

    def test_legacy_prompt_refusal_without_usage_truncates_before_scoring(self) -> None:
        episode, result = self._step(_action(text="", input_tokens=None, output_tokens=None, metadata=None))
        self.assertTrue(result[3])
        self.assertEqual(result[4]["truncation_reason"], "context_exhausted")
        self.assertEqual(episode.calls, [])

    def test_explicit_prompt_overflow_metadata_truncates(self) -> None:
        episode, result = self._step(_action(
            text="",
            input_tokens=0,
            output_tokens=0,
            metadata={"nemo_gym_context_window_exceeded": "true"},
        ))
        self.assertTrue(result[3])
        self.assertEqual(result[4]["turn_rewards"], episode.rewards)
        self.assertEqual(episode.calls, [])

    def test_exact_and_over_sequence_limit_drop_the_turn(self) -> None:
        for total_tokens in (32_768, 32_769):
            with self.subTest(total_tokens=total_tokens):
                episode, result = self._step(_action(
                    input_tokens=total_tokens - 2048,
                    output_tokens=2048,
                ))
                self.assertTrue(result[3])
                self.assertEqual(result[4]["turn_rewards"], episode.rewards)
                self.assertEqual(episode.calls, [])

    def test_max_output_completion_below_sequence_limit_is_scored(self) -> None:
        episode, result = self._step(_action(
            input_tokens=30_719,
            output_tokens=2048,
            text="valid capped answer",
        ))
        self.assertTrue(result[3])
        self.assertEqual(result[4]["truncation_reason"], "max_output_tokens")
        self.assertEqual(result[1], 1.0)
        self.assertEqual(episode.calls, ["valid capped answer"])

    def test_first_turn_exhaustion_masks_and_removes_all_output(self) -> None:
        result = self._run_agent(
            {"turn_rewards": [], "turn_details": [], "truncation_reason": "context_exhausted"},
            [{"role": "assistant", "content": ""}],
        )
        self.assertEqual(result.response.output, [])
        self.assertTrue(result.instance_config["mask_sample"])
        self.assertEqual(result.reward, 0.0)

    def test_partial_exhaustion_keeps_completed_prefix_only(self) -> None:
        output = [
            {"role": "assistant", "content": "turn one"},
            {"role": "user", "content": "turn two prompt"},
            {"role": "assistant", "content": "turn two"},
            {"role": "user", "content": "over-budget prompt"},
            {"type": "reasoning", "content": "discarded"},
            {"role": "assistant", "content": "discarded"},
        ]
        result = self._run_agent(
            {"turn_rewards": [1.0, 0.5], "truncation_reason": "context_exhausted"},
            output,
        )
        self.assertEqual(result.response.output, output[:3])
        self.assertEqual(result.reward, 0.75)
        self.assertFalse(result.instance_config.get("mask_sample", False))

    def test_unrecognized_boundary_masks_instead_of_returning_invalid_log(self) -> None:
        result = self._run_agent(
            {
                "turn_rewards": [1.0],
                "turn_details": [{"turn_idx": 1}],
                "truncation_reason": "context_exhausted",
            },
            [{"role": "assistant", "content": "ambiguous"}],
        )
        self.assertEqual(result.response.output, [])
        self.assertEqual(result.info["turn_rewards"], [])
        self.assertEqual(result.info["turn_details"], [])
        self.assertEqual(result.reward, 0.0)
        self.assertTrue(result.instance_config["mask_sample"])
        self.assertTrue(result.mask_sample)


if __name__ == "__main__":
    unittest.main()
