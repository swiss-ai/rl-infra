# Historical configurations

Earlier IFGym debug configurations and the configuration equivalence snapshots are available in Git history. The snapshots were captured from commit `7f025a9` before the restructure; launch snapshots included the former IFGym environment and baseline overrides. Completed checkpoints also contain their resolved `config.yaml`.

These records describe historical runs. Use the current expert configuration for new runs.

`apertus8b-debug.sh` retains the one-node Apertus 1.5 8B smoke-test command;
set `DRY_RUN=1` to inspect it. Optional curriculum tools are in `runtime/`,
KISTI-specific support is in `kisti/`, and historical diagnostics are in
`diagnostics/`. These optional paths are separate from the standard Clariden run.
