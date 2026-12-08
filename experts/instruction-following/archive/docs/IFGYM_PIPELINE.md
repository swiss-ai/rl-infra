> Historical documentation. Retired configurations and launchers remain available in Git history.

# IFGym training pipeline on Clariden

This document describes the current `rl-infra` launch path for IFGym, the NeMo Gym servers, and the NeMo-RL trainer. Paths are relative to `rl-infra` unless stated otherwise. The working 200-step experiment used Apertus-8B-Instruct. A Chonk IFGym recipe and a Chonk training run have not yet been verified.

## Components and repository layout

```mermaid
flowchart LR
    subgraph workspace[if-gym workspace]
        CHECKERS[ifgym: constraint checkers]
        GYM_SRC[Gym: IFGym server and agent]
        DATA_SRC[v3 multiturn dataset]
        INFRA[rl-infra]
    end
    subgraph infra[rl-infra]
        TASK[envs: task and datasets]
        RECIPE[recipes and experiments: training settings]
        BACKEND[backends: setup, patches and launch]
        SITE[sites: cluster and storage settings]
    end
    INFRA --- TASK
    INFRA --- RECIPE
    INFRA --- BACKEND
    INFRA --- SITE
    BACKEND -->|stage IFGym| GYM_SRC
    GYM_SRC --> CHECKERS
    DATA_SRC -->|convert to JSONL| TASK
```

| Path | Purpose |
| --- | --- |
| `run.sh` | Combines a task and recipe, prepares the stack, and submits a job. |
| `envs/` | Task configurations: datasets, prompts, Gym selection, and reward environment. |
| `recipes/` | Named training setups, including the IFGym Apertus 8B recipe. Recipes inherit settings from `experiments/` or NeMo-RL. |
| `experiments/grpo-chonk/` | Chonk model staging and inherited training configurations. |
| `sites/load.sh`, `sites/alps.env` | Resolve site defaults, filesystem locations, Slurm settings, and container settings. |
| `backends/nemo-rl/` | Generic NeMo-RL setup, container integration, Slurm launcher, and patches. |
| `backends/nemo-rl/apertus2/` | Apertus 2 image, source pins, setup, Gym setup, and model-specific patches. |
| `backends/nemo-rl/apertus2/ifgym/` | IFGym checkout preparation, Gym staging, and backend tests. |
| `experts/instruction-following/scripts/runtime/run.sh` | Select an IFGym model recipe and submit an experiment. |
| `envs/ifgym.yaml` | IFGym task, Gym configuration, and dataset processor. |
| `experiments/ifgym/ifgym-baseline.yaml` | Shared dataset paths and logging settings. |
| `experiments/ifgym/*-ifgym-*.yaml` | Model and node layouts with math-baseline hyperparameters. |
| `experiments/ifgym/legacy/` | Archived Apertus 8B debug and 200-step configurations. |
| `../Gym/resources_servers/ifgym/` | IFGym episode state, deterministic scoring, server endpoints, and example data. |
| `../Gym/responses_api_agents/ifgym_agent/` | IFGym agent that runs the conversation and reports mean reward. |
| `../ifgym/` | Constraint definitions and deterministic instruction checkers. |

`envs/` describes a task. It does not necessarily contain the implementation of a Gym server. `backends/` prepares and launches the framework; the training loop lives in the pinned NeMo-RL checkout.

## Configuration and submission

```mermaid
flowchart TD
    USER[User: run.sh task.yaml and overrides] --> LOAD[sites/load.sh resolves site and stack settings]
    USER --> SELECT[run.sh selects recipe]
    TASK[envs task YAML] --> SELECT
    RECIPE[recipes training YAML] --> SELECT
    BASE[experiments and NeMo-RL default YAMLs] --> RECIPE
    SELECT --> MERGE[Generate config on scratch: recipe then task]
    MERGE --> OVERRIDES[Pass CLI overrides to trainer]
    LOAD --> SETUP[Apertus2 setup and optional Gym setup]
    OVERRIDES --> LAUNCH[Apertus2 launcher]
    SETUP --> LAUNCH
    LAUNCH --> PREFLIGHT[Preflight checks]
    PREFLIGHT --> SBATCH[Submit NeMo-RL ray.sub to Slurm]
```

`run.sh` selects the recipe named by the task's `defaults`, or the default Chonk vLLM/AdamW recipe. The `RECIPE` environment variable can select another recipe. The generated configuration merges the task over the recipe. Command-line overrides reach the training script last. The launcher determines the Slurm node count from `cluster.num_nodes` in the selected recipe.

For example, the repository's GSM8K task is `envs/gsm8k.yaml`. It selects the GSM8K dataset, five-shot prompt, math processor and verifier. The default Chonk recipe inherits a GSM8K experiment with 128 prompts and 16 generations per prompt, Megatron training and vLLM generation. The 12-node recipe assigns eight nodes to training and four to generation. IFGym has different task and advantage settings.

The IFGym launcher merges `envs/ifgym.yaml` with `experiments/ifgym/ifgym-baseline.yaml` into a temporary file named `ifgym.yaml`, and selects the requested model experiment as its recipe. The top-level `run.sh` recognizes that basename and selects a dedicated IFGym checkout. It also skips normal Chonk staging, so the IFGym launcher checks that the staged checkpoint exists first.

The experiments use the 2,000-row v3 training pool and 256-row validation set. They request 128 prompts per step, 16 generations per prompt, a global training batch of 512, and a 16,384-token sequence limit. They use learning rate `1e-6` without warmup, temperature 1, top-p 1, and the Chonk math loss settings. Per-turn IFGym rewards and the no-leave-one-out estimator are retained. With the baseline's one-epoch cap and a loader that drops incomplete batches, 2,000 prompts yield at most 15 full steps, even though the step cap is 58. The five-hour deadline can stop the run earlier.

The files are `$SCRATCH/ifgym-data/v3-multiturn-if-2k/train.jsonl` and `validation.jsonl`. The earlier comparison configurations are in `experiments/ifgym/legacy/`.

From the workspace root, select a layout and submit a job:

```bash
bash rl-infra/experts/instruction-following/scripts/runtime/run.sh apertus8b
bash rl-infra/experts/instruction-following/scripts/runtime/run.sh chonk-9n
bash rl-infra/experts/instruction-following/scripts/runtime/run.sh chonk-12n
```

The 8B layout uses one node with colocated DTensor training and vLLM. The Chonk layouts use eight trainer nodes and either one or four vLLM nodes. Chonk uses async GRPO; the pinned trainer does not support async GRPO with colocated vLLM, so 8B uses sync GRPO without importance correction. An Apertus 8B 16k debug run reached training but failed with a CUDA illegal memory access; the cause remains under investigation. Chonk still needs an integrated training run. All default to the `preemptable` partition and a five-hour limit. The launcher accepts a named `*-ifgym-*.yaml` file from `experiments/ifgym/` and NeMo-RL overrides after the selection. A shorter `JOB_TIME` also needs an earlier `checkpointing.checkpoint_must_save_by` override.

The model experiment files are in `experiments/ifgym/` and expose the GRPO, sampling, loss and checkpoint settings. Learning-rate overrides use `policy.optimizer.kwargs.lr` for 8B and `policy.megatron_cfg.optimizer.lr` for Chonk. Dataset and logging settings remain in `ifgym-baseline.yaml`, which is merged over the selected experiment.

The launchers use separate NeMo-RL and Gym checkouts and create a separate Gym server environment for each run. Setup and submission are serialized with a lock; the Slurm jobs can run concurrently after submission. The Python dependency overlay, Megatron and Bridge checkouts are shared. Do not update those shared dependencies while either job is using them. Each model uses one prepared checkout, so avoid launching two runs of the same model concurrently until the checkout staging process is isolated per run.

Megatron and DTensor use different optimizer implementations and distributed layouts, and the models use their own tokenizers and prompt formats. Identical numerical updates are not expected.

## Chonk checkpoint staging

```mermaid
flowchart TD
    PROFILE[sites/alps.env: CHONK_MODEL_SRC] --> MASTER[Capstor: pretrained long-context iteration 3576]
    STAGE[experiments/grpo-chonk/stage_model.sh] -->|reads site defaults| PROFILE
    MASTER -->|copy checkpoint shards and files| DEST[Scratch: models/apertus2-chonk-lc-iter3576]
    PIN[Script pins hfconverter revision] -->|fetch model and config Python files| DEST
    DEST --> MAP[Update config.json auto_map]
    MAP --> MODEL[NeMo-RL policy.model_name]
```

The Clariden source is `/capstor/store/cscs/swissai/infra01/apertus_checkpoints/v2/hf/chonk/pretraining/long_context/long-context-iter-0003576`. The default destination is `$SCRATCH/models/apertus2-chonk-lc-iter3576`. The source is approximately 202 GiB as reported by `du -sh` on this checkout.

The staging script copies checkpoint files in parallel, fetches the Hugging Face model implementation at its pinned `hfconverter` revision, updates `config.json` to register the model classes, and checks the copied shard count. It skips files whose destination size already matches. On Alps the site profile defaults to copying. Other site profiles may select linking.

From the `rl-infra` directory, the intended staging command is:

```bash
bash experiments/grpo-chonk/stage_model.sh
```

The script may read `~/.git-credentials` and use a GitHub token when fetching model code. It needs network access and write access to scratch. A successful staging ends with a `done` message and matching source and destination shard counts. On this workspace, staging completed with 44 of 44 shards at `$SCRATCH/models/apertus2-chonk-lc-iter3576`.

## Source and Gym staging

```mermaid
flowchart TD
    PIN[apertus2/pin: URLs, revisions and PRs] --> PREP[ifgym/prepare_checkout.sh]
    PATCHES[NeMo-RL and Apertus2 patches] --> PREP
    PREP --> CLONE[Dedicated pinned NeMo-RL checkout on scratch]
    CLONE --> GYMSETUP[apertus2/setup-gym.sh]
    GYMPIN[Pinned Gym revision and Gym patches] --> GYMSETUP
    GYMSETUP --> GYM[Pinned Gym checkout inside NeMo-RL]
    SOURCES[Workspace IFGym server, agent, checker package] --> STAGE[ifgym/stage_ifgym.py]
    STAGE --> GYM
    GYM --> VENVS[Gym creates server Python environments at job start]
```

`prepare_checkout.sh` creates a new dedicated checkout, applies the specified upstream changes and local patches, and records a patch-stack fingerprint. It refuses to overwrite an existing destination. `setup-gym.sh` prepares the pinned Gym checkout and, when `IFGYM_ROOT` is set, calls `stage_ifgym.py`.

The staging script copies the IFGym resource server, agent, and checker package into marked directories inside the pinned Gym checkout. It adapts the checker dependency and the Gym configuration to that checkout. It refuses to overwrite an unmanaged target. Avoid staging into a checkout while jobs are using its files.

`0034-Gym-carry-IFGym-turn-rewards.patch` transports each rollout's turn reward vector into NeMo-RL. `0035-IFGym-per-turn-GRPO.patch` adds the per-turn advantage estimator and its adapter. Both are under `backends/nemo-rl/patches/nemo-rl/` and must be present in the prepared checkout used by IFGym.

## Slurm, container, and trainer startup

```mermaid
sequenceDiagram
    participant User
    participant Run as run.sh
    participant Launch as backends/nemo-rl/launch.sh
    participant Slurm
    participant Ray as ray.sub and Ray
    participant Driver as Apertus2 driver.sh
    participant RL as NeMo-RL trainer
    participant Gym as NeMo Gym servers
    User->>Run: Task, recipe selection, CLI overrides
    Run->>Run: Setup source, image, Gym and generated config
    Run->>Launch: Config, node count, run name, overrides
    Launch->>Launch: Preflight and build command
    Launch->>Slurm: Submit ray.sub
    Slurm->>Ray: Allocate nodes and start container processes
    Ray->>Driver: Start driver on Ray head
    Driver->>Driver: Prepare Python overlay and W&B credentials
    Driver->>RL: Start run_grpo_nemo_gym.py
    RL->>Gym: Start Gym services and provide vLLM endpoint
    RL->>RL: Load policy, create workers and training data
```

On Alps, the EDF container definition mounts the source checkout at `/opt/nemo-rl` and makes the required site filesystems available. The Apertus 2 driver uses the container's Python 3.12 and a runtime dependency overlay. The launcher runs NeMo-RL's `ray.sub` through Slurm and passes the resolved config, resource settings, checkpoint directory, log directory and CLI overrides to the trainer.

When W&B is enabled through `WANDB_PROJECT`, the launcher supplies the project and run name. The driver reads the key from `WANDB_KEY_FILE` when configured. For the IFGym debug wrappers, the default entity is `nutemmax-epfl` and the project is `if-gym`.

## One IFGym training step

```mermaid
sequenceDiagram
    participant Data as Training JSONL
    participant RL as NeMo-RL GRPO
    participant Agent as IFGym agent
    participant Model as vLLM policy
    participant Server as IFGym resource server
    participant Check as Deterministic checkers
    Data->>RL: Prompt and episode metadata
    RL->>Agent: Request G rollouts for each prompt
    Agent->>Server: Reset episode
    loop Each conversation turn
        Agent->>Model: Generate assistant response
        Model-->>Agent: Response and generation information
        Agent->>Server: Step with assistant response
        Server->>Check: Evaluate active constraints
        Check-->>Server: Pass, fail, or checker error
        Server-->>Agent: Turn reward, details, next prompt or termination
    end
    Agent-->>RL: Trajectory mean and per-turn rewards
    RL->>RL: Compute per-turn group advantages
    RL->>RL: Apply advantages to generated tokens and update policy
    RL->>Model: Synchronize updated policy weights for later rollouts
```

`../Gym/resources_servers/ifgym/prepare_nemogym_dataset.py` samples the official v3 train and validation splits and wraps each episode as a Gym JSONL row. The row carries the first prompt, `agent_ref`, sample ID and episode metadata. The resource server keeps per-session episode state. Each turn records the response, active constraint IDs, checker outcomes and reward in `info.turn_details`.

For a turn, the reward is the number of passed checks divided by the number of checks that ran. If no checks ran, the reward is zero. Checker errors are recorded in the turn details. The agent reports the mean of turn rewards as the trajectory reward. The custom estimator instead groups rollouts by prompt and turn, normalizes their turn rewards with sample standard deviation (`correction=1`), and assigns each result to that turn's generated tokens. It uses no leave-one-out baseline. Prompt and padding tokens do not receive those advantages. A turn with fewer than two valid peers or no reward variation has zero advantage.

Episodes can have different lengths. A prompt-turn group is formed from valid rollouts that reached that turn. The Gym agent can execute multiple conversation turns inside a single NeMo-RL Gym rollout; `grpo.max_rollout_turns` alone is not the conversation length.

## Outputs and inspection

The launcher writes under `$OUT`, normally `$SCRATCH/nemo-rl` on this setup:

| Location | Contents |
| --- | --- |
| `configs/<run>.yaml` | Generated config that references the selected recipe and copied task. Referenced files must remain available to reproduce that config. |
| `slurm/<jobid>-logs/ray-driver.log` | Trainer and driver output. |
| `slurm/<jobid>-<run>.out` | Slurm and Ray launcher output. |
| `logs/<run>/` | Metrics, W&B files, and per-step training data. |
| `results/<run>/` | Checkpoints and, when configured, Gym rollout dumps. |

The completed 200-step IFGym run saved `results/ifgym-debug-200steps-20261107-015406/rollouts/validation_step*.jsonl`. Each line is a full Gym result. Its `responses_create_params` contains the input, and `info` contains the sample ID, turn rewards, turn prompts, generated response text, constraint IDs, and checker outcomes. The separate `train_data_step*.jsonl` files contain tokenized training data, masks, rewards, and advantages. Patch `0036` adds `train_weights*.jsonl` for synchronous training, matching the existing asynchronous training dumps. The older run predates this patch and has no synchronous training rollout dumps. W&B full-result tables are configured separately.

Validation in that run used the same 256 validation examples at each evaluation, with one generation per prompt and temperature zero. The dataset is a fixed sample of the official v3 validation split. Training used a 2,000-row v3 train pool, two prompts per step and six rollouts per prompt.

## Related documentation

- [IFGym training](experts/instruction-following/archive/docs/IFGYM_TRAINING.md) describes the implementation, reward calculation, and training setup.
- [NeMo Gym troubleshooting](experts/instruction-following/archive/docs/NEMO_GYM_TROUBLESHOOTING.md) records setup and runtime failures.
- [Repository README](README.md) describes the general backend and cluster setup.
