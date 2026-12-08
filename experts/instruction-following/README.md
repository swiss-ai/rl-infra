# Instruction-following expert

`base.yaml` is the 12-node Chonk IF-Gym run. `dev/chonk-9n.yaml` and `dev/apertus8b.yaml` inherit it and select their original model recipes. Recipes retain the pre-migration optimizer, batch, generation, scheduler and model settings. The expert overrides the shared checkpoint and validation defaults to retain its existing experiments.

| Task | Nodes | Prompts × generations | Context | New tokens | Async |
| --- | ---: | ---: | ---: | ---: | --- |
| `instruction-following` | 12 | 128 × 16 | 16384 | 2048 | yes, in-flight updates |
| `dev/chonk-9n.yaml` | 9 | 128 × 16 | 16384 | 2048 | yes |
| `dev/apertus8b.yaml` | 1 | 32 × 16 | 32768 | 2048 | no |

The recipes use `context_parallel.preserve_recipe: true`. Their explicit packing, generation limit and parallel layout stay fixed when the launcher reads `context`. Apertus retains disabled packing and its original 16K packing budgets.

## Datasets

Generated episodes live in personal Store under `/capstor/store/cscs/swissai/infra01/users/$USER/datasets/ifgym/outputs/`. They must be wrapped for `NemoGymDataset` before a standard expert launch. The curriculum wrapper performs this conversion in its existing workflow.

For standard expert tasks, prepare the full dataset in a compute allocation:

```bash
export RL_DATA_DIR=/capstor/store/cscs/swissai/infra01/users/$USER/datasets
python3.11 experts/instruction-following/scripts/prepare_datasets.py \
  --generated-root "$RL_DATA_DIR/ifgym/outputs/rl-v1" \
  --output-root "$RL_DATA_DIR/ifgym/nemo-gym/rl-v1"
```

The expert reads wrapped `single/train.jsonl` and `single/validation.jsonl`. Override `data.train.data_path` and `data.validation.data_path` to select another prepared phase. Missing files fail preflight. Direct Clariden expert launches default `RL_DATA_DIR` to the personal datasets directory above.

## Launch

```bash
DRY_RUN=1 bash run.sh instruction-following
DEBUG=1 bash run.sh experts/instruction-following/dev/apertus8b.yaml
bash run.sh instruction-following
```

Use `PARTITION=highprio QOS=highprio2 ACCOUNT=infra01` on Clariden. A standard `DEBUG=1` run has three steps, no validation or checkpoints. A full standard launch derives the checkpoint deadline from its walltime as described in `docs/MIGRATION.md`.

The ordered single → multi curriculum needs checkpoint handoffs, dataset conversion, runtime validation and per-phase limits. Its cluster wrapper remains in the backend:

```bash
bash backends/nemo-rl/job/instruction-following/launch-clariden.sh \
  --model apertus8b --dataset-root "$RL_DATA_DIR/ifgym/outputs/rl-v1"
bash backends/nemo-rl/job/instruction-following/launch-kisti.sh \
  --model chonk-v2 --dataset-root /appsdata/$USER/datasets/ifgym/outputs/rl-v1 \
  --rollout-save-interval 20 --setup-inode-budget "$AUDITED_INODE_BUDGET"
```

The backend `launch_training.sh` retains the editable KISTI/Clariden command. Existing model-version, single-allocation, recovery, inode, secret-file and archive checks remain active. New Clariden outputs use iopsstor scratch; new archive destinations use personal Store. Saved resume plans retain their archive destination.

## Runtime and verification

Preparation lives under `backends/nemo-rl/setup/instruction-following/`. Select a fresh `IFGYM_RUNTIME_ROOT` whenever the patch stack changes. An active runtime must stay unchanged.

```bash
bash backends/nemo-rl/setup/instruction-following/prepare-clariden.sh --dry-run
python3.11 experts/instruction-following/scripts/check_config_equivalence.py --checkout "$IFGYM_NEMO_RL_DIR"
IFGYM_NEMO_RL_DIR="$IFGYM_NEMO_RL_DIR" \
PYTHONPATH=backends/nemo-rl/job/instruction-following \
python3.11 -m unittest discover -s backends/nemo-rl/job/instruction-following/tests
```

The equivalence check compares every training leaf with the captured `7f025a9` configs. Only phase dataset bindings, the moved frame path, the overridable model path and the false default for full-response logging are normalized. `--frozen MODEL CONFIG` also checks a launch-frozen config.

`archive/` retains historical task values. Path-only changes follow the restructure mapping. `scripts/` contains data builders and checks. Training drivers and their runtime helpers live under the backend's `job/instruction-following/` directory.
