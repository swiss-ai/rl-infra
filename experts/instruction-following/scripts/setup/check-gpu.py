#!/usr/bin/env python3
"""GPU smoke check called by prepare-clariden.sbatch after runtime setup."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile

import torch
from transformers import AutoConfig, AutoTokenizer
from nemo_rl.algorithms.ifgym_grpo_adapter import IFGymPerTurnGRPOAdvantageEstimator

root = Path(os.environ["IFGYM_ROOT"])
source = Path(os.environ.get("IFGYM_DATA_ROOT", f"/capstor/store/cscs/swissai/infra01/users/{os.environ['USER']}/datasets/ifgym")) / "outputs/rl-debug"
spec = importlib.util.spec_from_file_location("ifgym_data", root / "Gym/resources_servers/ifgym/prepare_nemogym_dataset.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
with tempfile.TemporaryDirectory() as temporary:
    outputs = adapter.prepare_generated_root(source, Path(temporary))
    wrapped = next(iter(outputs.values()))[0]
    with wrapped.open() as source_file:
        row = json.loads(source_file.readline())
model = os.environ.get("IFGYM_CHONK_MODEL_DIR") or os.environ.get("IFGYM_APERTUS_MODEL_DIR")
if not model:
    raise ValueError("Set IFGYM_CHONK_MODEL_DIR to the staged Chonk export before runtime verification")
if os.environ.get("IFGYM_CHONK_MODEL_DIR"):
    config = AutoConfig.from_pretrained(model, trust_remote_code=True)
    assert config.model_type == "apertus2", "Staged Chonk model has the wrong architecture"
    assert (Path(model) / "MODELING_SOURCE").is_file(), "Chonk modeling-code provenance is missing"
tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

tokens = tokenizer.encode(row["responses_create_params"]["input"][0]["content"])
assert tokens, "Dataset prompt produced no tokens"
assert torch.cuda.is_available(), "CUDA is unavailable"
assert torch.ones(16, device="cuda").sum().item() == 16
print(json.dumps({"status": "runtime-verified", "gpu": torch.cuda.get_device_name(),
                  "visible_gpus": torch.cuda.device_count(), "prompt_tokens": len(tokens),
                  "wrapped_splits": len(outputs), "advantage_estimator": IFGymPerTurnGRPOAdvantageEstimator.__name__,
                  "model": model, "training_verified": False}, indent=2))
