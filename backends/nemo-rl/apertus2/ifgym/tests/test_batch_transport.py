"""Exercise ragged IFGym rewards with the pinned NeMo-RL batch container.

Run with the patched NeMo-RL checkout on PYTHONPATH in its usual environment:

    PYTHONPATH=/path/to/NeMo-RL python -m pytest -q test_batch_transport.py

The module skips when that checkout is not installed locally; no network is used.
"""

import io

import pytest

torch = pytest.importorskip("torch")
batched_data_dict = pytest.importorskip(
    "nemo_rl.distributed.batched_data_dict",
    reason="requires the pinned NeMo-RL checkout and its dependencies on PYTHONPATH",
)
BatchedDataDict = batched_data_dict.BatchedDataDict


def test_ragged_rewards_survive_group_collation_row_selection_and_checkpoint():
    first = BatchedDataDict(
        {
            "ifgym_turn_rewards": [[1.0, 0.0], [0.0, 1.0]],
            "row_ids": torch.tensor([11, 12]),
        }
    )
    second = BatchedDataDict(
        {
            "ifgym_turn_rewards": [[0.2], [0.3, 0.4, 0.5]],
            "row_ids": torch.tensor([21, 22]),
        }
    )
    batch = BatchedDataDict.from_batches([first, second])
    assert batch["row_ids"].tolist() == [11, 12, 21, 22]
    assert batch["ifgym_turn_rewards"] == [
        [1.0, 0.0],
        [0.0, 1.0],
        [0.2],
        [0.3, 0.4, 0.5],
    ]

    sliced = batch.slice(1, 3)
    assert sliced["row_ids"].tolist() == [12, 21]
    assert sliced["ifgym_turn_rewards"] == [[0.0, 1.0], [0.2]]
    selected = batch.select_indices([3, 0])
    assert selected["row_ids"].tolist() == [22, 11]
    assert selected["ifgym_turn_rewards"] == [[0.3, 0.4, 0.5], [1.0, 0.0]]

    # ReplayBuffer saves a state dict containing complete trajectory batches.
    buffer = io.BytesIO()
    torch.save({"trajectories": [{"batch": batch}]}, buffer)
    buffer.seek(0)
    restored = torch.load(buffer, weights_only=False)["trajectories"][0]["batch"]
    assert restored["row_ids"].tolist() == [11, 12, 21, 22]
    assert restored["ifgym_turn_rewards"] == batch["ifgym_turn_rewards"]


def test_collating_groups_with_missing_reward_column_fails_closed():
    ifgym = BatchedDataDict(
        {"ifgym_turn_rewards": [[1.0]], "row_ids": torch.tensor([1])}
    )
    other = BatchedDataDict({"row_ids": torch.tensor([2])})
    with pytest.raises(KeyError, match="ifgym_turn_rewards"):
        BatchedDataDict.from_batches([ifgym, other])
