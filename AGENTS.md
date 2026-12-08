# Working in rl-infra (for agents and people)

rl-infra trains one RL expert per domain (STEM, chat, code, tool use, ...) on the Apertus 2 models with NeMo-RL.
`README.md` explains how a run is put together; `docs/repository-map.md` says what every file does.

## Where to work

Work in the folder of the expert you were given, `experts/<expert>/`:

- `dev/`: variants and experiments (`defaults: ../base.yaml` plus what they change). New work starts here.
- `base.yaml`: the expert's official run. Change it only when the expert's owner wants that change as the default.
- `archive/`: runs as they ran. Do not edit them; copy one into `dev/` to run it again with changes.
- `scripts/`: the expert's data builders, environment setup and tests.

Ask the maintainers before changing:

- `recipes/`: the training setup (model, optimizer, algorithm, batch, node layout), shared by every expert. A
  setting only your expert needs goes into its task file as an override.
- `experts/main.yaml`: the settings every expert shares.
- `run.sh`, `backends/` (except new NeMo-RL patches, below) and `sites/`.
- Files in `shared/` and in other experts' folders. A new piece only your expert uses belongs in
  `experts/<expert>/`; it goes into `shared/` once a second expert takes it in.

## Structure and readability

Many people and agents read and change this repository: keep it modular and easy to follow.

- One file, one purpose. Every file starts with a comment (scripts, yaml, templates) or a docstring (Python) that
  says what it is, what calls it and how to run it, and has a line in `docs/repository-map.md`; both change with the
  file.
- Files go where their kind lives: settings in yaml (`recipes/`, `experts/`), code in scripts, other pieces (chat
  templates, frames, prompts) in their own folder under `shared/` or the expert's folder. No data or run outputs in
  git.
- A backend is a folder under `backends/` with `launch.sh` (what `run.sh` calls) and `README.md` at the top and one
  folder per stage of a launch, as in `backends/nemo-rl/`: `env/` (stack, container), `setup/` (sources, models,
  data), `config/` (configuration and checks before submission), `job/` (what runs in the allocation),
  `diagnostics/` (tests by hand), `patches/`. Its README has a table of the folders.
- Extend before adding: a new key or flag in the existing launcher, recipe or script, not a second copy of it.
- A setting has one home: a task does not repeat what its recipe sets unless it changes it, and a script reads a value
  from the config or the environment instead of hard-coding it.
- Scripts stop early with a message that says what to change (`set -euo pipefail`, checks before submission) and
  show what they would do with `DRY_RUN=1`.
- Names say what a file is (`recipes/sft/minichonk.yaml`); a rename updates every reference in the same commit.
- A commit does one thing, and its message says what changed and why.

## Code changes go in as patches

If your expert needs a change in NeMo-RL, Gym or another repository a run uses (a new environment, a verifier, a
fix), add a patch; `backends/nemo-rl/patches/README.md` explains how.

- Number it after the highest existing number, with a subject no other patch has.
- Never edit, renumber or remove an existing patch; correct one with a new patch.
- Leave other experts' runs unchanged: add a new environment, or put new behaviour behind a config key that is off
  by default.
- Export it with `git format-patch` from your own clone, so it keeps its author.
- Check the series: in a fresh worktree at the pin, every patch applies in order with `git am -3`.

## Running

- `DRY_RUN=1 bash run.sh <task>` before every launch: nodes, context, overrides and the preflight report, no job.
- `DEBUG=1 bash run.sh <task>` to test: 3 steps, no validation, no checkpoints, 2 hours.
- `bash run.sh <task>` is a full run and logs to W&B.
- Datasets go under `${oc.env:RL_DATA_DIR}/...` and your own files under `${oc.env:RL_USER_HOME}/...`. Committed
  files hold no personal absolute paths and no secrets.
- Login nodes are shared: data preparation, downloads and model loading run in jobs.
- Do not cancel or change jobs, clones or files you did not start.

## Commits

- Work on a branch and open a pull request to `main`; do not push to `main`.
- A run worth keeping goes into `docs/runs.md` (command, job, result); a finished run's task file into `archive/`.
- A branch from before the restructure: `docs/MIGRATION.md`, section 7.
