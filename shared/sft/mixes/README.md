# SFT and NTP mix and validation configs

Per-run training mix specs, validation rule configs, generated summaries, and templates for Apertus 2 SFT and
interleaved NTP runs.

## Two supported mix workflows

1. **`rl-infra` YAML mix builder (`backends/megatron-sft/setup/mix.sh` / `mix.py`):** recommended for **NTP `parts`
   mixes** (combining pretraining documents, on-policy RL traces, and off-policy SFT replay with per-part ratios,
   `loss_weight`, and built-in `validation/`) and explicit token-budget SFT mixes (e.g. `lc5b-e001-*.yaml`,
   `lc5b-*.yaml`, `minichonk-ntp-*.yaml`).
   - **Physical copy mode (default, `subset_mode: copy`):** writes compact contiguous `subsets/*/tokens.bin` files via
     parallel `pread`/`pwrite`. Best when mixes will be staged to node-local NVMe or copied cleanly across filesystems.
   - **Zero-copy index mode (`ZERO_COPY=1`, `--zero-copy`, or `subset_mode: index`):** writes only a small `.idx` view
     preserving the original byte pointers and symlinks the source `.bin` (0 bytes copied, seconds to build). Ideal for
     fast NTP sweeps on shared Lustre/scratch (`lc5b-e001-t01`..`t04`); avoid naive `-L` NVMe staging of small subsets
     since the symlink points at the full source `.bin`.
2. **Standalone SFT mix and validation utilities (`swiss-ai/sft-data-apertus2`, `scripts/mix/`):** `build_mix.py`,
   `make_subset_index.py`, and `merge_validation.py` (PR `#64`). Always zero-copy (`depth: 2`, `tokens.{bin,idx}`),
   supports domain-relative rules (`repeat`, `fraction`, `relative_to`) plus `all`/`proportional`/`fixed` per-domain
   validation merging, and writes `MIX.md`, `SUMMARY.md`, `datasets.txt`, and `validation.txt`. Best for production SFT
   cold-start staging runs (`v0.5+`, MegaChonk).

## Where configs and archives live

- **Generic standalone SFT utilities (`swiss-ai/sft-data-apertus2`)**: `scripts/mix/` holds the standalone mixing and
  validation merge/subsample utilities with no run-specific rules or cluster paths.
- **Historical `chonk-sft-v0.4` archive (`swiss-ai/pretrain`)**: Mix and validation configs, manifests, and summaries
  for `chonk-sft-v0.4` stay archived in `apertus-2/sft/runs/chonk-sft-v0.4-clariden/mix/`.
- **Run configs (`swiss-ai/rl-infra`, this directory)**: Commit YAML mix specs (`<mix>.yaml`) or per-run JSON/YAML rule
  configs and generated summaries (`MIX.md`, `SUMMARY.md`) here under `shared/sft/mixes/` (never only on
  `/iopsstor/scratch`), alongside the task YAML and frozen `datasets.txt` / `validation.txt` lists in `shared/sft/`.

See the [Apertus Handbook: After the lock: mixing, validation, and training](https://apertus-handbook.swissai.svc.cscs.ch/engineering/models/apertus-2/post-training/sft-runs/#after-the-lock-mixing-validation-and-training)
and [`docs/interleaved-ntp.md`](../../../docs/interleaved-ntp.md) for the end-to-end workflows.

## Option 1: Building YAML SFT/NTP mixes with `backends/megatron-sft/setup/mix.sh`

```bash
# Dry-run: count selected documents, tokens, and part shares without writing files
DRY_RUN=1 bash backends/megatron-sft/setup/mix.sh shared/sft/mixes/lc5b-e001-t02-sft20.yaml

# Physical copy mode (default): writes compact contiguous subset .bin files under ${SFT_OUT}/data/<name>/
bash backends/megatron-sft/setup/mix.sh shared/sft/mixes/lc5b-e001-t02-sft20.yaml

# Zero-copy index mode: writes .idx views + .bin symlinks (0 B copied, seconds to build)
ZERO_COPY=1 bash backends/megatron-sft/setup/mix.sh shared/sft/mixes/lc5b-e001-t02-sft20.yaml
```

You can also pin the mode inside a YAML spec with `subset_mode: copy` (default) or `subset_mode: index`; setting
`ZERO_COPY=1` or `ZERO_COPY=0` in the environment (or `--zero-copy` / `--subset-mode` on `mix.py`) overrides the spec.
Validate any mix (copy or zero-copy, depth 1 or depth 2) before training with:

```bash
DEEP=1 bash backends/megatron-sft/config/check.sh shared/sft/lc5b-e001-t02-sft20.yaml
```

## Option 2: Building production SFT mixes with `sft-data-apertus2/scripts/mix/`

Two JSON templates in this directory mirror the `chonk-sft-v0.4` rules as a starting point for new SFT runs:

- [`template-v0.4-mix-rules.json`](template-v0.4-mix-rules.json): per-domain training mix rules (`repeat`,
  `target_tokens`, `fraction`, or `relative_to`).
- [`template-v0.4-val-rules.json`](template-v0.4-val-rules.json): per-domain validation merge and subsampling rules
  (`all`, `proportional`, or `fixed`).

Copy the templates into a per-run directory (`shared/sft/mixes/<run>/<run>-mix-rules.json` and
`shared/sft/mixes/<run>/<run>-val-rules.json`), update `"name"` in `<run>-mix-rules.json` to match the new mix (do not
reuse `"v0.4-chonk-131k-v1"`), adjust domain rules, and run `build_mix.py` and `merge_validation.py` from a checkout of
`swiss-ai/sft-data-apertus2` (`$SFT_DATA_REPO`) with `$RL_INFRA_REPO` pointing to this repository.

### 1. Build the training mix (`build_mix.py`)

```bash
# Dry-run: check domain token totals and estimated step count before writing anything
python "$SFT_DATA_REPO/scripts/mix/build_mix.py" \
  --data /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --mix /iopsstor/scratch/cscs/$USER/sft-data/<run>-v1 \
  --sub /iopsstor/scratch/cscs/$USER/sft-data/subsets/<run>-v1 \
  --config "$RL_INFRA_REPO/shared/sft/mixes/<run>/<run>-mix-rules.json"

# Apply: validate indexes, create symlinks and subset indexes, write MIX.md + datasets.txt + mix_manifest.json
python "$SFT_DATA_REPO/scripts/mix/build_mix.py" \
  --data /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --mix /iopsstor/scratch/cscs/$USER/sft-data/<run>-v1 \
  --sub /iopsstor/scratch/cscs/$USER/sft-data/subsets/<run>-v1 \
  --config "$RL_INFRA_REPO/shared/sft/mixes/<run>/<run>-mix-rules.json" \
  --apply
```

### 2. Merge and subsample validation sets (`merge_validation.py`)

```bash
# Dry-run: preview per-domain source counts, doc counts, and token counts
python "$SFT_DATA_REPO/scripts/mix/merge_validation.py" batch \
  --staging-dir /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --out-dir /iopsstor/scratch/cscs/$USER/sft-data/<run>-val-merged \
  --config "$RL_INFRA_REPO/shared/sft/mixes/<run>/<run>-val-rules.json" \
  --dry-run

# Apply: write per-domain <domain>.{bin,idx} (+ .loss_weights), validation.txt, SUMMARY.md, and manifest.json
python "$SFT_DATA_REPO/scripts/mix/merge_validation.py" batch \
  --staging-dir /capstor/store/cscs/swissai/infra01/apertus-2-sft-staging/runs/<run>/tokenized \
  --out-dir /iopsstor/scratch/cscs/$USER/sft-data/<run>-val-merged \
  --config "$RL_INFRA_REPO/shared/sft/mixes/<run>/<run>-val-rules.json"
```

### 3. Record outputs in `rl-infra`

After applying both steps, keep outputs organized per run to avoid filename collisions across runs:
- Commit the rule configs and generated summaries under `shared/sft/mixes/<run>/` (`<run>-mix-rules.json`,
  `<run>-val-rules.json`, `MIX.md`, and `SUMMARY.md`).
- Copy `datasets.txt` to `shared/sft/<run>-datasets.txt` and `validation.txt` to `shared/sft/<run>-validation.txt`,
  referenced by `data.manifest` and `validation.sets` in `shared/sft/<run>.yaml` (with `data.depth: 2`).
