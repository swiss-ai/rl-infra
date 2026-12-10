# Sizes: how many nodes a run takes

A run's size is the `size:` key of its task (default `cheap`, `experts/main.yaml`) or `SIZE=` at launch. run.sh turns it
into node counts and, for a named size, into trainer and vLLM settings. Judge servers (`env.judge_pool`) come on top.

| Size | Nodes | Defined by |
|---|---|---|
| `lite` | the base trainer, half the base vLLM | the recipe's `nodes: {trainer, inference}` and run.sh |
| `cheap` | the base | the same |
| `expensive` | twice the base | the same |
| `ultra` | twice the base trainer, four times the base vLLM | the same |
| `<trainer>+<vLLM>` | explicit counts, e.g. `16+32` | the same |
| `<n>g+<m>g` | one node, its GPUs split between trainer and vLLM, e.g. `2g+2g` (MiniChonk's `lite`) | run.sh |
| `budget` | the smallest trainer that fits the model, 2 vLLM nodes, async GRPO | `recipes/sizes/<recipe>.yaml` |
| `budget-sync` | the budget trainer with vLLM on the same GPUs, sync GRPO | `recipes/sizes/<recipe>.yaml` |

Base layouts: Chonk SFT v0.2 8 trainer + 8 vLLM nodes (`lite` 8 + 4, `expensive` 16 + 16, `ultra` 16 + 32), MegaChonk
32 + 32, MiniChonk 1 + 1 (`lite` is one node, 2g+2g).

## Named sizes

A tier only scales the node counts of the recipe's base layout. A smaller trainer needs settings of its own (pipeline
stages, expert split, where the optimizer state lives, vLLM's share of a GPU), so a named size lives in a file next to
the recipe, `recipes/sizes/<recipe>.yaml`, one entry per size:

- `nodes: {trainer, inference}`: the node counts;
- `config`: NeMo-RL settings, written into a file between the recipe and the task (the task's files still win);
- `long_context: {above, config}`: more settings for a context above `above` tokens;
- `max_context`: the longest context the size takes; run.sh refuses a longer one before submitting;
- `base`: a size whose entries apply first (`budget-sync` builds on `budget`).

Batch, staleness and data stay with the task. A recipe without the file, or without the size in it, refuses the name
("not implemented"); a variant recipe (`defaults: chonk-sftv02.yaml`) uses the file of the recipe it builds on.

| Recipe | Named sizes | Measured (docs/runs.md) |
|---|---|---|
| `chonk-sftv02.yaml` | `budget` (4 + 2), `budget-sync` (4 + 0); up to 64K | 32K, 128 x 8: async about 400 s per step, sync about 1,200 s; 512 x 16: about 2 h per step both |
| `megachonk.yaml`, `minichonk.yaml`, `minichonk-single-controller.yaml` | none | |
