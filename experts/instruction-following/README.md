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

To regenerate RL episodes, point the expert wrapper at a readable input root containing `source-datasets/*/eligible_seed_tasks.jsonl` and `related-chains/chains.jsonl`. The verified current personal Store input pool is group-readable to `infra01`; it has not been established as identical to older shared pools. Set `INPUT_ROOT` to the intended pool and run from the `rl-infra` checkout:

```bash
INPUT_ROOT=/path/to/verified/ifgym/inputs
python3.11 experts/instruction-following/scripts/generate_dataset.py \
  --inputs-root "$INPUT_ROOT" --train-total 3000 --profile mixed \
  --non-verifiable-ratio 0.3 --dry-run
```

The wrapper uses the parent IF-Gym checkout and its configs. Set `IFGYM_ROOT` or `--ifgym-root` if it is not the parent directory. `IFGYM_PYTHON` selects a Python with the parent project's dependencies and is also the default job Python; `--python-bin` can select another job Python. The work root defaults to `/iopsstor/scratch/cscs/$USER/datasets/ifgym`; `--work-root` may select another CSCS scratch path. The parent frontend supports size, seed, profiles and common or per-type overrides. Pass `--submit` to submit a job. New resolved configs and separate single, random and correlated outputs remain on scratch. Use `prepare_datasets.py` afterward to wrap the generated episodes for Nemo Gym. The existing wrapped personal Store files are not group-readable.

For standard expert tasks, prepare the full dataset in a compute allocation:

```bash
export RL_DATA_DIR="$SCRATCH/datasets"
export RAW_DATA_ROOT="/capstor/store/cscs/swissai/infra01/users/$USER/datasets/ifgym/outputs/rl-v1"
python3.11 experts/instruction-following/scripts/prepare_datasets.py \
  --generated-root "$RAW_DATA_ROOT" \
  --output-root "$RL_DATA_DIR/ifgym/nemo-gym/rl-v1"
```

The expert reads wrapped `single/train.jsonl` and `single/validation.jsonl`. Override `data.train.data_path` and `data.validation.data_path` to select another prepared phase. Missing files fail preflight. Direct Clariden expert launches default `RL_DATA_DIR` to `$SCRATCH/datasets`; durable raw datasets remain in personal Store.

## Launch

```bash
DRY_RUN=1 bash run.sh instruction-following
DEBUG=1 bash run.sh experts/instruction-following/dev/apertus8b.yaml
bash run.sh instruction-following
```

Use `PARTITION=highprio QOS=highprio2 ACCOUNT=infra01` on Clariden. A standard `DEBUG=1` run has three steps, no validation or checkpoints. A full standard launch derives the checkpoint deadline from its walltime as described in `docs/MIGRATION.md`.

The ordered single → multi curriculum needs checkpoint handoffs, dataset conversion, runtime validation and per-phase limits. Its cluster wrapper lives under this expert’s `scripts/runtime/`:

```bash
bash experts/instruction-following/scripts/runtime/launch-clariden.sh \
  --model apertus8b --dataset-root "$RAW_DATA_ROOT"
bash experts/instruction-following/scripts/runtime/launch-kisti.sh \
  --model chonk-v2 --dataset-root /appsdata/$USER/datasets/ifgym/outputs/rl-v1 \
  --rollout-save-interval 20 --setup-inode-budget "$AUDITED_INODE_BUDGET"
```

`scripts/runtime/launch_training.sh` retains the editable KISTI/Clariden command. Existing model-version, single-allocation, recovery, inode, secret-file and archive checks remain active. New Clariden outputs use iopsstor scratch; new archive destinations use personal Store. Saved resume plans retain their archive destination.

## Runtime and verification

Preparation lives under `experts/instruction-following/scripts/setup/`. Select a fresh `IFGYM_RUNTIME_ROOT` whenever the patch stack changes. An active runtime must stay unchanged.

```bash
bash experts/instruction-following/scripts/setup/prepare-clariden.sh --dry-run
python3.11 experts/instruction-following/scripts/check_config_equivalence.py --checkout "$IFGYM_NEMO_RL_DIR"
IFGYM_NEMO_RL_DIR="$IFGYM_NEMO_RL_DIR" \
PYTHONPATH=experts/instruction-following/scripts/runtime \
python3.11 -m unittest discover -s experts/instruction-following/scripts/runtime/tests
```

The equivalence check compares every training leaf with the captured `7f025a9` configs. Only phase dataset bindings, the moved frame path, the overridable model path and the false default for full-response logging are normalized. `--frozen MODEL CONFIG` also checks a launch-frozen config.

`archive/` retains historical task values. Path-only changes follow the restructure mapping. `scripts/` contains data builders and checks. Training drivers and runtime helpers live under this expert’s `scripts/runtime/` directory.

## Chonk v3 and both conversation lengths

`dev/chonk-v3.yaml` selects the Chonk v0.3 iteration 17903 export. The model supports 131K positions; the IF recipe retains 16K context. `scripts/setup/stage-model.py` uses the pinned vendored loading code and links every shard, leaving the Store export unchanged.

To prepare all turn regimes without altering the official curriculum phases, add `--all-conversations` to `scripts/prepare_datasets.py`. It round-robin interleaves single, random and correlated episodes into `all-conversations/train.jsonl` and `validation.jsonl`. Its manifest records total and first-batch single/multi counts. The larger rl-v1 pool has 96,000 training and 12,000 validation episodes.

The bounded Chonk test uses `SIZE=8+3` for 11 nodes, 8 trainers and 3 vLLM replicas. It retains 128 prompts × 16 generations and the existing optimizer settings. Pass the explicit all-conversations paths as `data.train.data_path` and `data.validation.data_path`; `DEBUG=1` makes three steps with validation and checkpoints disabled.

Custom documentation and the migration trail live in `archive/docs/`, captured config values in `archive/equivalence/` and model recipes in `archive/recipes/`. Shared NeMo/Gym patches retain their original shared backend location.

Future IF launches, including DEBUG, save console logs and raw Gym rollout JSONL on iopsstor scratch. The expert container sets `WANDB_CONSOLE=wrap`, a supported W&B SDK mode, so stdout/stderr after W&B initialization also appear in its run logs. Earlier runs initialized with console capture off retain their complete driver/Slurm logs on scratch; those files can be uploaded after completion. Standard DEBUG tasks do not automatically archive to Store.

After submitting a standard run, queue its archive separately:

```bash
bash experts/instruction-following/scripts/archive-run.sh "$OUT" --after-job "$JOB_ID" --dry-run
bash experts/instruction-following/scripts/archive-run.sh "$OUT" --after-job "$JOB_ID"
```

The `xfer` job waits for training to end, including a failed training job, then copies the run into `/capstor/store/cscs/swissai/infra01/users/$USER/ifgym/runs/` and verifies file contents with checksums. It preserves the scratch copy. For a run whose checkpoints are outside `$OUT`, add `--checkpoints "$CHECKPOINT_DIR"`; those files are archived under `checkpoints/`. `ARCHIVE_COMPLETE.txt` records verification and whether a requested checkpoint directory existed. Transfer logs stay under `/iopsstor/scratch/cscs/$USER/ifgym/transfer-logs/`.
