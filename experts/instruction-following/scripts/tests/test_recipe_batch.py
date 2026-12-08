"""Verify the standard Chonk v3 rollout and optimizer batch sizes."""
from pathlib import Path
import yaml


def test_v3_training_batch_matches_one_rollout():
    expert = Path(__file__).resolve().parents[2]
    cfg = yaml.safe_load((expert / "dev/recipes/chonk-v3.yaml").read_text())
    grpo, policy = cfg["grpo"], cfg["policy"]
    assert (grpo["num_prompts_per_step"], grpo["num_generations_per_prompt"]) == (128, 16)
    assert policy["train_global_batch_size"] == 2048
    assert policy["train_micro_batch_size"] == 1
    assert grpo["num_prompts_per_step"] * grpo["num_generations_per_prompt"] == policy["train_global_batch_size"]
