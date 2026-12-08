> Historical documentation. Retired configurations and launchers remain available in Git history.

# IFGym training with NeMo Gym and NeMo-RL

For the current model configurations and pipeline, see [IFGym pipeline](experts/instruction-following/archive/docs/IFGYM_PIPELINE.md). The Chonk configuration has not yet been validated in a training run.

## Status

IFGym's server, agent, example dataset, and per-turn GRPO patches are implemented. The server has CPU tests against both the workspace Gym checkout and the Gym revision pinned by the Apertus 2 backend. A 200-step Apertus 8B run completed; the Chonk configuration remains unverified.

## Components

The IFGym repository contains the original instruction checkers in `ifgym/` and the previous VeRL training implementation in `train/mt/`. The `Gym/` directory contains a NeMo Gym checkout. Its IFGym resource server is in `Gym/resources_servers/ifgym/`; the agent is in `Gym/responses_api_agents/ifgym_agent/`. The `rl-infra/` repository manages NeMo-RL, cluster configuration, and patches applied to pinned dependencies.

NeMo Gym runs the agent and resource server as services. The agent sends each user prompt to a model and passes the generated response to the resource server. The resource server maintains an independent episode for each session, evaluates the active constraints, and returns the next prompt and turn reward. NeMo-RL collects the resulting trajectory and performs the policy update.

The original IFGym package is a Python dependency of the resource server. Installing only the server files is insufficient: its Python environment must also contain the `ifgym` package and its dependencies.

## Dataset and verification

Each JSONL row describes an episode and contains an initial `responses_create_params.input`, an `agent_ref`, and an `episode`. The episode uses IFGym's conversation representation, including turn prompts, constraint introduction and revocation events, and `active_constraints` with their IDs and arguments. The server validates the active constraint schedule against the events. The example dataset at `Gym/resources_servers/ifgym/data/example.jsonl` contains ten synthetic three- or four-turn episodes; it is a test fixture, not a training split.

`agent_ref` selects `ifgym_agent`. The initial user message must match the first turn's `rendered_prompt`. Every turn contains a prompt and an `active_constraints` list. A constraint identifies an entry in `ifgym.instructions.instructions_registry.INSTRUCTION_DICT`, provides its `kwargs`, and has a handle connecting it to the introduction and revocation events. History-dependent checkers receive previous assistant responses from the server. Use the original conversation serializer to produce matching events and active snapshots; `Gym/resources_servers/ifgym/generate_examples.py` is a complete example. Unknown constraint IDs and missing required arguments are rejected. The supplied agent configuration has `max_steps: 10`; increase it when using longer episodes.

Each turn's reward is the number of passed active checks divided by the number of checks run. A check that cannot be constructed is skipped; a check that raises during evaluation counts as failed. The server records original constraint IDs, arguments, effective history, check outcomes, errors, responses, and rewards in `info.turn_details`; the per-turn vector is in `info.turn_rewards`. The trajectory scalar is the mean of observed turn rewards.

To replay a full Gym result against the original checkers from the Gym directory, install the Gym and IFGym dependencies and run:

```bash
PYTHONPATH=.. python -m resources_servers.ifgym.verify_rollout \
  --dataset resources_servers/ifgym/data/example.jsonl \
  --rollouts /path/to/full-rollouts.jsonl
```

## Per-turn GRPO

The stock NeMo-RL Gym path supplies one scalar reward per trajectory to its GRPO estimator. That estimator broadcasts a single advantage over generated tokens. It therefore does not implement IFGym's per-turn credit assignment.

The Apertus 2 backend includes NeMo-RL patches `0034` and `0035`. The first carries turn rewards into the training batch. The second adds `ifgym_per_turn_grpo`, which identifies generated assistant-token spans and groups sibling rollouts by prompt. For each group and turn, it computes `(reward - group_mean) / (sample_std + 1e-6)` and applies that advantage only to that turn's assistant tokens. A turn reached by fewer than two valid siblings has zero advantage. Masked samples are excluded from the statistics. Missing or misaligned rewards raise an error.

The estimator rejects scalar-based dynamic sampling, zero-advantage group filtering, reward shaping or scaling, reward penalties, advantage clipping, KL in the reward, and the data-plane path. These options would otherwise change or filter the per-turn objective. The scalar trajectory mean is retained for reporting.

## Dependency setup

`backends/nemo-rl/env/pin` identifies the NeMo-RL and Gym revisions used by this backend. `setup.sh` prepares the NeMo-RL checkout and applies the NeMo-RL patches. It creates local Git commits when merging and applying patches; do not run it if commits are not authorized. `setup-gym.sh` prepares the pinned Gym checkout and applies its Gym patches. Gym builds isolated server environments using the container's Python.

When `IFGYM_ROOT` points to the IFGym repository, `setup-gym.sh` calls `ifgym/stage_ifgym.py`. The staging script copies the resource server, agent, and original checker package into the pinned Gym checkout, rewrites the checker's local dependency path, and removes the environment-server block that is specific to the newer workspace checkout. Existing target directories must carry the `.ifgym-managed` marker; unmanaged directories are not overwritten. The IFGym launcher sets `IFGYM_ROOT` automatically. Staging updates managed files in place and should not run concurrently with jobs using the same checkout.

The launcher selects dedicated prepared NeMo-RL checkouts for Chonk and Apertus 8B. Prepare a new dedicated checkout without creating commits as follows; the destination must not exist:

```bash
cd ~/if-gym/rl-infra
bash experts/instruction-following/scripts/setup/prepare_checkout.sh \
  "${SCRATCH:-/iopsstor/scratch/cscs/$USER}/ifgym-nemo-rl-8b-rollouts/nemo-rl"
bash experts/instruction-following/scripts/setup/prepare_checkout.sh \
  "${SCRATCH:-/iopsstor/scratch/cscs/$USER}/ifgym-nemo-rl-chonk-rollouts/nemo-rl"
```

The preparation script applies the four upstream changes and the `rl-infra` patches to the Git index. The `IFGYM_PREPARED_CHECKOUT=1` setup path uses that checkout without creating commits. Setup of the remaining dependencies requires network access and the container image specified by the site profile.

The runtime container must see the staged Gym checkout, the dataset path, and any required NLTK data. The `ifgym` Conda environment used for local tests is separate from Gym's isolated server environments.

The container image and its mounts are configured by `backends/nemo-rl/env/stack.env` and `edf.toml.template`. The driver uses Python 3.12 from the image; `pydeps.sh` installs an additional runtime overlay. Each Gym service has its own virtual environment, built from its `pyproject.toml`. For IFGym, staging places a copy of the checker package inside the pinned Gym checkout so the resource-server dependency is available at the same path on each node. NLTK's English tokenizer data must be available through `NLTK_DATA`; the IFGym launcher defaults it to the submitting user's `~/nltk_data`.

## Training configuration and observability

An IFGym NeMo-RL configuration selects `grpo.adv_estimator.name: ifgym_per_turn_grpo`, sets `normalize_rewards: true` and `use_leave_one_out_baseline: false`, and supplies a `NemoGymDataset` JSONL file and the Gym config path. A deployable configuration must also select a model, resource layout, sequence lengths, and training and validation datasets appropriate to the cluster. The example dataset is for integration testing.

The comparison enables W&B and full Gym result tables. The launcher uses `WANDB_PROJECT` and optionally `WANDB_ENTITY`; it reads an API key from `WANDB_API_KEY` or the file in `WANDB_KEY_FILE` (default `~/.wandb_api_key`). Full-result tables contain prompts and generated responses. When `env.rollout_dir` is configured, validation and training rollouts are also written as full Gym JSONL results, including readable prompts, responses, and per-turn rewards. Patch `0036` adds training dumps for synchronous GRPO; asynchronous training already writes them. Per-turn advantage metrics are not yet separately verified in W&B.

The current IFGym experiments limit each response to 2,048 generated tokens and the whole conversation to 16,384 tokens. If the model server reports context exhaustion without generating an answer, IFGym truncates the episode before checking that nonexistent answer; rewards for completed turns remain aligned with their generated tokens. A rollout with no generated turn is flagged for NeMo-RL's existing zero-loss masking path. A genuinely generated empty answer is still checked. The full result records `info.truncation_reason: context_exhausted`, and the per-agent W&B metric `train/ifgym_agent/context_exhausted/mean` reports the fraction of training rollouts with that reason. This metric and the truncation handling need confirmation in an integrated run.

These changes are in the workspace Gym server and agent, the IFGym environment configuration, and the experiment YAMLs. They use the existing prepared NeMo-RL patches; they do not require a new NeMo-RL patch or checkout. Launch setup stages the current workspace Gym sources into the selected checkout before submission, so do not stage into a checkout that a running job is using.

For a reproducible one-node debug run, use `bash experts/instruction-following/scripts/runtime/apertus8b-debug.sh`. It requests the debug partition for 90 minutes, saves after each completed step, retains one periodic checkpoint by recency, and requests a final save and stop around 80 minutes. It sets `CUDA_LAUNCH_BLOCKING=1` on DTensor trainer workers to help locate GPU errors; this can slow training. It does not reduce the dataset or override `grpo.max_num_steps`.

With the prepared checkouts and credentials in place, submit a job from `rl-infra` with:

```bash
bash experts/instruction-following/scripts/runtime/run.sh apertus8b
bash experts/instruction-following/scripts/runtime/run.sh chonk-9n
bash experts/instruction-following/scripts/runtime/run.sh chonk-12n
```

Each command submits a Slurm job and prints its job ID and log paths. Set `DRY_RUN=1` to inspect the launch command without submitting. The experiments request 128 prompts and 16 rollouts per prompt. See [IFGym pipeline](experts/instruction-following/archive/docs/IFGYM_PIPELINE.md) for the model layouts, dataset and job limits.

## Verification

The workspace Gym test suite covers schedule reconstruction, individual checkers, reward replay, session handling, and mocked complete and truncated rollouts. The same tests have been run against the pinned Gym checkout, with the newer environment-server registry test skipped. The debug CPU job `ifgym/tests/debug_cpu.sbatch` tests the per-turn estimator against the original VeRL implementation and exercises checker rewards through the patched training adapter. It does not start a model or run an optimizer step.

The earlier 200-step Apertus 8B run completed with different settings. The new 16k configurations still require integrated runs to check memory use, rollouts, per-turn token advantages, W&B records, and an optimizer step.
