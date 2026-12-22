# SFT mix and validation configs

Per-run training mix and validation rule configs, generated summaries, and templates for future Apertus 2 SFT runs
(`v0.5+` and MegaChonk).

## Where scripts and configs live

- **Generic mixing and validation utilities (`swiss-ai/sft-data-apertus2`)**: `scripts/mix/` (`build_mix.py`,
  `make_subset_index.py`, `merge_validation.py`; PR `#64`) holds the reusable scripts with no run-specific rules or
  cluster paths.
- **Historical `chonk-sft-v0.4` archive (`swiss-ai/pretrain`)**: Mix and validation configs, manifests, and summaries
  for `chonk-sft-v0.4` stay archived in `apertus-2/sft/runs/chonk-sft-v0.4-clariden/mix/`.
- **Future SFT runs (`swiss-ai/rl-infra`, this directory)**: Commit per-run mix/validation rule configs and generated
  summaries (`MIX.md`, `SUMMARY.md`) here under `shared/sft/mixes/` (never only on `/iopsstor/scratch`), alongside the
  task YAML and frozen `datasets.txt` / `validation.txt` lists in `shared/sft/`.

See the [Apertus Handbook: After the lock: mixing, validation, and training](https://apertus-handbook.swissai.svc.cscs.ch/engineering/models/apertus-2/post-training/sft-runs/#after-the-lock-mixing-validation-and-training)
for the end-to-end SFT workflow.

## Templates

Two JSON templates in this directory mirror the `chonk-sft-v0.4` rules as a starting point for new runs:

- [`template-v0.4-mix-rules.json`](template-v0.4-mix-rules.json): per-domain training mix rules (`repeat`,
  `target_tokens`, `fraction`, or `relative_to`).
- [`template-v0.4-val-rules.json`](template-v0.4-val-rules.json): per-domain validation merge and subsampling rules
  (`all`, `proportional`, or `fixed`).

`chonk-v0.2-minichonk.yaml` is a legacy MiniChonk mix config for `backends/megatron-sft/setup/mix.sh`; for new runs
use `swiss-ai/sft-data-apertus2/scripts/mix/` with JSON/YAML rule files like the templates above.

## Running the mix and validation builders

Copy the templates to run-specific rule files (for example `shared/sft/mixes/<run>-mix-rules.json` and
`shared/sft/mixes/<run>-val-rules.json`), adjust domain rules, and run `build_mix.py` and `merge_validation.py` from a
checkout of `swiss-ai/sft-data-apertus2` (`$SFT_DATA_REPO`) with `$RL_INFRA_REPO` pointing to this repository.

### 1. Build the training mix (`build_mix.py`)

```bash
# Dry-run: check domain token totals and estimated step count before writing anything
python "$SFT_DATA_REPO/scripts/mix/build_mix.py" \
  --data /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --mix /iopsstor/scratch/cscs/$USER/sft-data/<run>-v1 \
  --sub /iopsstor/scratch/cscs/$USER/sft-data/subsets/<run>-v1 \
  --config "$RL_INFRA_REPO/shared/sft/mixes/template-v0.4-mix-rules.json"

# Apply: validate indexes, create symlinks and subset indexes, write MIX.md + datasets.txt + mix_manifest.json
python "$SFT_DATA_REPO/scripts/mix/build_mix.py" \
  --data /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --mix /iopsstor/scratch/cscs/$USER/sft-data/<run>-v1 \
  --sub /iopsstor/scratch/cscs/$USER/sft-data/subsets/<run>-v1 \
  --config "$RL_INFRA_REPO/shared/sft/mixes/template-v0.4-mix-rules.json" \
  --apply
```

### 2. Merge and subsample validation sets (`merge_validation.py`)

```bash
# Dry-run: preview per-domain source counts, doc counts, and token counts
python "$SFT_DATA_REPO/scripts/mix/merge_validation.py" batch \
  --staging-dir /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --out-dir /iopsstor/scratch/cscs/$USER/sft-data/<run>-val-merged \
  --config "$RL_INFRA_REPO/shared/sft/mixes/template-v0.4-val-rules.json" \
  --dry-run

# Apply: write per-domain <domain>.{bin,idx} (+ .loss_weights), validation.txt, SUMMARY.md, and manifest.json
python "$SFT_DATA_REPO/scripts/mix/merge_validation.py" batch \
  --staging-dir /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --out-dir /iopsstor/scratch/cscs/$USER/sft-data/<run>-val-merged \
  --config "$RL_INFRA_REPO/shared/sft/mixes/template-v0.4-val-rules.json"
```

### 3. Record outputs in `rl-infra`

After applying both steps, commit the run's rule configs and generated summaries (`MIX.md`, `SUMMARY.md`) under
`shared/sft/mixes/` and copy `datasets.txt` and `validation.txt` into `shared/sft/` (referenced by `data.manifest` and
`validation.sets` in the task YAML, with `data.depth: 2`).
