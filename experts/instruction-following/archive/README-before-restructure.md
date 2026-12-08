> Historical documentation. Retired configurations and launchers remain available in Git history.

# Instruction-following training

Run these commands from the IF-Gym checkout. This branch includes upstream `rl-infra/main` and the IF-Gym integration. The move to the `restructure` branch's `experts/instruction-following/{base.yaml,dev,archive,scripts}` layout is planned after Clariden verification. Medical, Lean, code and STEM on `origin/restructure` use that layout; the current directory retains the existing `main` launch interface until that migration.

## Clariden

Clariden uses partition `highprio`, QoS `highprio2`, account `infra01`, and EDF containers. `highprio2` is passed with `--qos`, separately from `--partition`. The defaults were checked against live Slurm on 2026-12-08. Override `CLARIDEN_PARTITION`, `CLARIDEN_QOS`, or `CLARIDEN_ACCOUNT` together when selecting another queue.

Prepare a fresh runtime and check imports, dataset conversion, tokenization and CUDA in one bounded Slurm job:

```bash
bash rl-infra/experts/instruction-following/scripts/setup/prepare-clariden.sh --dry-run
bash rl-infra/experts/instruction-following/scripts/setup/prepare-clariden.sh
```

`IFGYM_RUNTIME_ROOT` selects the destination, defaulting to `$SCRATCH/ifgym-runtime/clariden`. The script refuses to overwrite an existing NeMo-RL checkout. Its UV cache, package overlay and Gym venvs are isolated from existing runtimes. Success writes `runtime.json`; this verifies runtime startup, not a training step.

After the preparation job succeeds, use its bindings:

```bash
export IFGYM_RUNTIME_ROOT="$SCRATCH/ifgym-runtime/clariden"
export IFGYM_NEMO_RL_DIR="$IFGYM_RUNTIME_ROOT/nemo-rl"
export IFGYM_PROJECTS_DIR="$IFGYM_RUNTIME_ROOT/projects"
# Set IFGYM_EDF_NAME to the value in runtime.json.
bash rl-infra/experts/instruction-following/scripts/runtime/launch-clariden.sh \
  --model apertus8b \
  --dataset-root "/capstor/store/cscs/swissai/infra01/users/$USER/datasets/ifgym/outputs/rl-debug" \
  --time 00:30:00 --dry-run
```

Remove `--dry-run` to invoke the workflow. Add `-- --mode debug --dataset debug --phases single` for a bounded, single-phase debug run. Use `--model chonk-v2 --nodes 12` for the existing Chonk recipe; it needs its model-specific runtime and checkpoint validation before training. `PY` or `IFGYM_PYTHON` selects the host interpreter. The default is `$HOME/miniconda3/envs/ifgym/bin/python`.

## KISTI

The KISTI command uses the same `train.sh` and workflow with the HANGANG site profile, Pyxis containers, partition `intTest`, and account `in0138`. It does not inherit Clariden's QoS.

```bash
bash rl-infra/experts/instruction-following/scripts/runtime/launch-kisti.sh \
  --model chonk-v2 --nodes 12 --dataset-root /appsdata/$USER/datasets/ifgym/outputs/rl-80000 \
  --rollout-save-interval 10 --setup-inode-budget 10000 --dry-run
```

`launch_training.sh` remains the existing editable KISTI launcher with automatic CPU runtime preparation. Operational details are in the parent IF-Gym repository's `kisti-docs/ifgym/` guides.

## Persistent datasets

Clariden dataset generation and workflow defaults use your personal Capstor Store:

```text
/capstor/store/cscs/swissai/infra01/users/$USER/datasets/ifgym/
  inputs/source-datasets/
  inputs/related-chains/chains.jsonl
  outputs/<dataset-version>/
```

`IFGYM_DATA_ROOT` changes that root; explicit dataset paths still take precedence. Input task pools must exist before generating a new dataset. Existing config files retain their recorded paths; generate a fresh config set for the new defaults.

The preserved `outputs/rl-debug` has 600 episodes: 160 train, 20 validation and 20 test for each of single, random and correlated. It has 2,606 turns and 6.55 MiB of raw JSONL; `preservation.json` records the source and SHA-256 checksums. Training outputs, checkpoints, wrapped dataset copies and caches remain on scratch. `/capstor/scratch` is scratch storage, not persistent Store.

For new datasets, use the parent repository's `scripts/generate_rl_configs.sh` and `scripts/generate_rl_dataset_job.sh` with `--cluster clariden`. Generation jobs default to `--partition=highprio --qos=highprio2 --account=infra01`; KISTI defaults are unchanged.
