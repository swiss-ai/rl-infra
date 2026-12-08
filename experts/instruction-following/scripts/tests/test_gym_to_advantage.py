"""Exercise the Gym checker rewards through the patched NeMo-RL estimator."""

import importlib
import json
import subprocess
from pathlib import Path

import torch


def test_checker_rewards_reach_the_matching_generated_tokens(tmp_path, monkeypatch):
    task_dir = Path(__file__).resolve().parents[4] / "backends/nemo-rl"
    workspace = Path(__file__).resolve().parents[5]
    modules = {
        "0072-Gym-carry-IFGym-turn-rewards.patch": [
            "nemo_rl/experience/ifgym_turn_rewards.py",
        ],
        "0073-IFGym-per-turn-GRPO.patch": [
            "nemo_rl/algorithms/ifgym_per_turn_grpo.py",
            "nemo_rl/algorithms/ifgym_grpo_adapter.py",
        ],
    }
    for patch, paths in modules.items():
        subprocess.run(
            [
                "git",
                "apply",
                *(f"--include={path}" for path in paths),
                str(task_dir / "patches/nemo-rl" / patch),
            ],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
    monkeypatch.syspath_prepend(str(workspace / "Gym"))
    monkeypatch.syspath_prepend(str(workspace))
    monkeypatch.syspath_prepend(str(tmp_path))
    from resources_servers.ifgym.episode import Episode

    adapter = importlib.import_module("nemo_rl.algorithms.ifgym_grpo_adapter")
    transport = importlib.import_module("nemo_rl.experience.ifgym_turn_rewards")
    row = json.loads(
        (workspace / "Gym/resources_servers/ifgym/data/example.jsonl")
        .read_text()
        .splitlines()[0]
    )
    results = []
    for replies in (
        ("seed helps plants", "bad, response"),
        ("bad, response", "seed, bloom"),
    ):
        episode = Episode(row["episode"])
        for reply in replies:
            _, _, _, info = episode.step(reply)
        results.append(
            {
                "full_result": {
                    "info": info,
                    "reward": sum(episode.rewards) / len(episode.rewards),
                }
            }
        )
    turn_rewards = transport.extract_ifgym_turn_rewards(results)
    assert turn_rewards[0][0] > turn_rewards[1][0]
    assert turn_rewards[0][1] < turn_rewards[1][1]

    def message(role, count):
        return {
            "role": role,
            "token_ids": torch.arange(count),
            "token_loss_mask": torch.full((count,), int(role == "assistant")),
        }

    logs = [
        [
            message("user", 2),
            message("assistant", 2),
            message("user", 1),
            message("assistant", 3),
        ],
        [
            message("user", 2),
            message("assistant", 1),
            message("user", 1),
            message("assistant", 2),
        ],
    ]
    mask = torch.tensor([[0, 0, 1, 1, 0, 1, 1, 1], [0, 0, 1, 0, 1, 1, 0, 0]])
    advantage = adapter.IFGymPerTurnGRPOAdvantageEstimator().compute_advantage(
        prompt_ids=torch.tensor([[7], [7]]),
        rewards=torch.tensor([result["full_result"]["reward"] for result in results]),
        mask=mask,
        repeated_batch={"message_log": logs, "ifgym_turn_rewards": turn_rewards},
    )
    assert advantage[0, 2] > 0 and advantage[1, 2] < 0
    assert advantage[0, 5] < 0 and advantage[1, 4] > 0
    assert torch.all(advantage[mask == 0] == 0)
