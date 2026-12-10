# Instruction-following expert

`base.yaml` is the current 12-node Chonk v3 IF-Gym run: 131,072 tokens for the full conversation and up to 8,192 generated tokens per turn. `dev/apertus8b-debug.yaml` retains the one-node Apertus 8B reference and its original numerical settings. Its default checkpoint is `Apertus-8B-Instruct-2509`. Retired configurations are available in Git history. The expert overrides shared checkpoint and validation defaults to preserve experiment behavior. [HANDOFF.md](HANDOFF.md) records the current test, scope restrictions and planned non-verifiable reward/judge work.

| Task | Nodes | Prompts × generations | Full context | New tokens per turn | Async |
| --- | ---: | ---: | ---: | ---: | --- |
| `instruction-following` / `dev/chonk-v3-12n.yaml` | 12 | 128 × 16 | 131072 | 8192 | yes, in-flight updates |
| `dev/chonk-v3-11n.yaml`, optional | 11 | 128 × 16 | 131072 | 8192 | yes, in-flight updates |
| `dev/chonk-v3-14n.yaml`, optional | 14 | 128 × 16 | 131072 | 8192 | yes, in-flight updates |
| `dev/apertus8b-debug.yaml` | 1 | 32 × 16 | 32768 | 2048 | no |

Run variants live in `dev/`; `scripts/configs/` contains mechanical runtime assets rather than run configurations.

The Chonk v3 default global batch is 2,048, giving one optimizer update per GRPO step with 128 prompts × 16 generations.

The recipes use `context_parallel.preserve_recipe: true`. Their explicit packing, generation limit and parallel layout stay fixed when the launcher reads `context`. Apertus retains disabled packing and its original 16K packing budgets.

## Datasets

Generated episodes live in personal Store under `/capstor/store/cscs/swissai/infra01/users/$USER/datasets/ifgym/outputs/`. They must be wrapped for `NemoGymDataset` before a standard expert launch. The dataset preparation script performs this conversion.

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

As in the other NeMo Gym experts, `grpo.max_val_samples` and `grpo.val_batch_size` stay null. Gym derives both from the supplied validation file and validates every row, with one generation per prompt here. The current test points to a 200-row file; full runs use their selected validation file without a separate size setting.

## Launch

```bash
DRY_RUN=1 bash run.sh experts/instruction-following/dev/chonk-v3-12n.yaml
DEBUG=1 bash run.sh experts/instruction-following/dev/apertus8b-debug.yaml
bash run.sh instruction-following
```

Use `PARTITION=highprio QOS=highprio2 ACCOUNT=infra01` on Clariden. A standard `DEBUG=1` run has three steps, no validation or checkpoints. A full standard launch derives the checkpoint deadline from its walltime as described in `docs/MIGRATION.md`.

`dev/chonk-v3-12h.yaml` is a checkpoint-enabled base for future 12-hour ablations. It validates before step 0, every ten steps and at the end. It selects no ablation or new dataset: policy, reward and data settings inherit the current base. Check it without submitting:

```bash
DEBUG=0 DRY_RUN=1 bash run.sh experts/instruction-following/dev/chonk-v3-12h.yaml
```

It saves weights and optimizer state every 10 GRPO steps and retains the latest two recovery checkpoints. With 128 prompts × 16 generations and global batch 2,048, each GRPO step contains one optimizer update, so this cadence is 10 optimizer updates. The period is provisional; calibrate a 30–60 minute interval after measuring actual step and checkpoint times. The launcher sets its save deadline to 11 hours 30 minutes; the trainer also saves at its final step. These are resumable Megatron checkpoints. A Hugging Face export is a separate conversion. Checkpoints use Capstor scratch; logs, rollouts and W&B files use Iopsstor. Archive selected completed checkpoints into personal Store after the run, using `archive-run.sh --checkpoints` below.

The active Clariden path uses `run.sh` with the task files above. KISTI-specific launch and setup material is archived under `archive/kisti/`; its current compatibility has not been established.

## Runtime and verification

Preparation lives under `experts/instruction-following/scripts/setup/`. Select a fresh `IFGYM_RUNTIME_ROOT` whenever the patch stack or dependencies change. An active runtime must stay unchanged.

```bash
bash experts/instruction-following/scripts/setup/prepare-clariden.sh --dry-run
IFGYM_NEMO_RL_DIR="$IFGYM_NEMO_RL_DIR" \
PYTHONPATH=experts/instruction-following/scripts/runtime \
python3.11 -m unittest discover -s experts/instruction-following/scripts/tests
```

`archive/` retains historical notes and optional KISTI material. `scripts/` contains data builders and checks. Training drivers and runtime helpers live under this expert’s `scripts/runtime/` directory.

The [judge calibration guide](scripts/judges/README.md) contains the semantic rubric decisions, draft calibration cases for C and Q, and the endpoint comparison command.

## Chonk v3 and both conversation lengths

`base.yaml` and its Chonk v3 dev variants select the Chonk v0.3 iteration 17903 export with 131,072-token conversation context and 8,192 new tokens per turn. The trainer uses CP16, PP2, EP16 and TP1, with KCP and FLA 0.5.2. Both packing budgets are 131,072 and padding is 32. Reaching a generation or context limit ends the episode gracefully; a context-overflow attempt and subsequent turns are dropped while completed turns are preserved. `scripts/setup/stage-model.py` uses the pinned vendored loading code and links every shard, leaving the Store export unchanged.

To prepare all turn regimes without altering the official curriculum phases, add `--all-conversations` to `scripts/prepare_datasets.py`. It round-robin interleaves single, random and correlated episodes into `all-conversations/train.jsonl` and `validation.jsonl`. Its manifest records total and first-batch single/multi counts. The larger rl-v1 pool has 96,000 training and 12,000 validation episodes.

The current 12-node layout uses eight training and four vLLM nodes. Optional 11- and 14-node variants use three and six vLLM nodes respectively, retaining the same eight training nodes. All retain 128 prompts × 16 generations and the existing optimizer settings. Memory controls enable CPU VMA binding, a 0.74 PyTorch memory fraction and expandable CUDA allocator segments; actual training must still establish memory fit. Pass the explicit all-conversations paths as `data.train.data_path` and `data.validation.data_path`; `DEBUG=1` makes three steps with validation and checkpoints disabled. For the requested five-step test with validation on 200 examples, use `DEBUG=0` and explicit GRPO overrides as recorded in the handoff.

Historical configuration notes live in `archive/README.md`, the migration trail in `archive/docs/`, and shared model recipes in `dev/recipes/`. Shared NeMo/Gym patches retain their original shared backend location.

Future IF launches, including DEBUG, save console logs and raw Gym rollout JSONL on iopsstor scratch. The expert container sets `WANDB_CONSOLE=wrap`, a supported W&B SDK mode, so stdout/stderr after W&B initialization also appear in its run logs. Earlier runs initialized with console capture off retain their complete driver/Slurm logs on scratch; those files can be uploaded after completion. Standard DEBUG tasks do not automatically archive to Store.

After submitting a standard run, queue its archive separately:

```bash
bash experts/instruction-following/scripts/archive-run.sh "$OUT" --after-job "$JOB_ID" --dry-run
bash experts/instruction-following/scripts/archive-run.sh "$OUT" --after-job "$JOB_ID"
```

The `xfer` job waits for training to end, including a failed training job, then copies the run into `/capstor/store/cscs/swissai/infra01/users/$USER/ifgym/runs/` and verifies file contents with checksums. It preserves the scratch copy. For a run whose checkpoints are outside `$OUT`, add `--checkpoints "$CHECKPOINT_DIR"`; those files are archived under `checkpoints/`. `ARCHIVE_COMPLETE.txt` records verification and whether a requested checkpoint directory existed. Transfer logs stay under `/iopsstor/scratch/cscs/$USER/ifgym/transfer-logs/`.
