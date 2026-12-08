import importlib.util
import math
import subprocess
import sys
import types
from pathlib import Path

import pytest
import torch


@pytest.fixture(scope="module")
def estimator(tmp_path_factory):
    root = Path(__file__).resolve().parents[4] / "backends/nemo-rl"
    patch = root / "patches/nemo-rl/0073-IFGym-per-turn-GRPO.patch"
    patch_dir = tmp_path_factory.mktemp("ifgym_nemo_rl_patch")
    module_path = "nemo_rl/algorithms/ifgym_per_turn_grpo.py"
    subprocess.run(
        ["git", "apply", f"--include={module_path}", str(patch)],
        cwd=patch_dir,
        check=True,
        capture_output=True,
        text=True,
    )
    module_spec = importlib.util.spec_from_file_location(
        "patched_per_turn_grpo", patch_dir / module_path
    )
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.per_turn_grpo_advantages


def run(estimator, turn_ids, rewards, reward_mask, group_ids):
    return estimator(
        torch.tensor(turn_ids, dtype=torch.long),
        torch.tensor(rewards, dtype=torch.float32),
        torch.tensor(reward_mask, dtype=torch.bool),
        group_ids,
    )


def test_opposite_turn_rewards_with_same_trajectory_mean(estimator):
    result = run(
        estimator,
        [[-1, 0, 0, -1, 1, 1, -1], [-1, 0, -1, 1, 1, 1, -1]],
        [[1, 0], [0, 1]],
        [[1, 1], [1, 1]],
        ["same-prompt", "same-prompt"],
    )
    expected = 0.5 / (math.sqrt(0.5) + 1e-6)
    torch.testing.assert_close(
        result,
        torch.tensor(
            [
                [0, expected, expected, 0, -expected, -expected, 0],
                [0, -expected, 0, expected, expected, expected, 0],
            ]
        ),
    )


def test_missing_turns_single_peer_and_independent_groups(estimator):
    result = run(
        estimator,
        [[0, -1, 1], [0, -1, -1], [0, -1, 1], [0, -1, 1]],
        [[1, 1], [0, 0], [0, 1], [0, 1]],
        [[1, 1], [1, 0], [1, 1], [1, 1]],
        ["a", "a", "b", "b"],
    )
    expected = 0.5 / (math.sqrt(0.5) + 1e-6)
    assert result[:, 0].tolist() == pytest.approx([expected, -expected, 0, 0])
    assert result[:, 1:].count_nonzero() == 0


def test_scalar_tensor_group_ids_group_by_value(estimator):
    result = estimator(
        torch.tensor([[0], [0]]),
        torch.tensor([[1.0], [0.0]]),
        torch.ones((2, 1), dtype=torch.bool),
        torch.tensor([4, 4]),
    )
    assert result[0, 0] > 0 and result[1, 0] < 0


def test_invalid_samples_are_excluded_from_normalization(estimator):
    result = estimator(
        torch.tensor([[0], [0], [0]]),
        torch.tensor([[1.0], [0.0], [1.0]]),
        torch.ones((3, 1), dtype=torch.bool),
        ["same", "same", "same"],
        sample_mask=torch.tensor([True, True, False]),
    )
    expected = 0.5 / (math.sqrt(0.5) + 1e-6)
    assert result.flatten().tolist() == pytest.approx([expected, -expected, 0])


def test_matches_original_verl_estimator(monkeypatch, estimator):
    registry = types.ModuleType("verl.trainer.ppo.core_algos")
    registry.register_adv_est = lambda name: lambda function: function
    monkeypatch.setitem(sys.modules, "verl", types.ModuleType("verl"))
    monkeypatch.setitem(sys.modules, "verl.trainer", types.ModuleType("verl.trainer"))
    monkeypatch.setitem(
        sys.modules, "verl.trainer.ppo", types.ModuleType("verl.trainer.ppo")
    )
    monkeypatch.setitem(sys.modules, "verl.trainer.ppo.core_algos", registry)
    original_path = Path(__file__).resolve().parents[5] / "train/mt/ifgym_advantage.py"
    if not original_path.is_file():
        pytest.skip("Original IFGym VeRL estimator is not present in this workspace")
    spec = importlib.util.spec_from_file_location(
        "original_ifgym_advantage", original_path
    )
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)

    turn_ids = torch.tensor(
        [
            [-1, 0, 0, -1, 1, 1, -1],
            [-1, 0, -1, 1, 1, 1, -1],
            [-1, 0, 0, -1, -1, -1, -1],
        ]
    )
    rewards = torch.tensor([[1.0, 0.25], [0.25, 1.0], [0.5, 0.0]])
    valid = torch.tensor([[True, True], [True, True], [True, False]])
    token_rewards = torch.zeros_like(turn_ids, dtype=torch.float32)
    for row in range(len(turn_ids)):
        for turn in range(rewards.shape[1]):
            positions = torch.where(turn_ids[row] == turn)[0]
            if len(positions):
                token_rewards[row, positions[-1]] = rewards[row, turn]
    groups = ["same", "same", "same"]
    expected, _ = original.compute_ifgym_per_turn_grpo_advantage(
        token_rewards, turn_ids >= 0, groups
    )
    torch.testing.assert_close(estimator(turn_ids, rewards, valid, groups), expected)


@pytest.mark.parametrize(
    "turn_ids,rewards,reward_mask",
    [
        ([[0, 1]], [[1.0, 0.0]], [[1, 0]]),  # generated turn has no score
        ([[0, -1]], [[1.0, 0.0]], [[1, 1]]),  # scored turn has no tokens
        ([[0, 2]], [[1.0, 0.0]], [[1, 1]]),  # out-of-range turn index
        ([[0, -2]], [[1.0, 0.0]], [[1, 0]]),  # invalid non-generated marker
        ([[1, 0]], [[1.0, 0.0]], [[1, 1]]),  # out of chronological order
        ([[0, -1]], [[float("nan"), 0.0]], [[1, 0]]),
    ],
)
def test_rejects_misaligned_or_invalid_data(estimator, turn_ids, rewards, reward_mask):
    with pytest.raises(ValueError):
        run(estimator, turn_ids, rewards, reward_mask, ["a"])
