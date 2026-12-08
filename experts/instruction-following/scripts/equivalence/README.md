# Configuration baseline

The three model JSON files were captured from `7f025a9` before merging restructure, using the existing workflow's defaults resolver and the prepared pinned NeMo-RL configs. The `*-launch.json` files additionally apply the old launcher's `envs/ifgym.yaml` and `ifgym-baseline.yaml`, including section replacement semantics.

`check_config_equivalence.py` compares every training leaf with the launch baselines. Data locations, the renamed shared frame, an optional model path binding and the existing false default for full-response logging are the only normalized values. It checks both expert task composition and optional launch-frozen configs. Runtime phase limits and checkpoint deadlines remain explicit command-line overrides in the curriculum workflow.
