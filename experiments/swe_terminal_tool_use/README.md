# SWE and terminal tool-use RL

GRPO on the Harbor verified tasks: SWE and terminal tasks from 15 validation campaigns, each checked
against its own solution. The agent is Terminus-2 through Gym's `harbor_agent`. Every trial runs in a
fresh OpenSandbox pod, and the task's tests, run in a second pod, give the reward. The task file is
`envs/harbor-verified-sft.yaml`, and the starting point is the SFT checkpoint in
`recipes/apertus2-chonk-sft17903-v0.3-vllm-adamw-tools.yaml` (chonk-lc-131k-v0.3 `iter_0017903`), the
task file's recipe. `envs/harbor-verified-sft-128K-context.yaml` is the same task at 128K context on
32 nodes; it takes its recipe from `experiments/long-context/recipes/code-sftv03-32n.yaml` instead.
The OpenCode variants (`envs/harbor-verified-sft-opencode.yaml`,
`envs/harbor-verified-sft-opencode-128K-context.yaml`, and the 48-node
`envs/harbor-verified-sft-opencode-128K-context-48n.yaml` using
`experiments/long-context/recipes/code-sftv03-48n.yaml`) replace Terminus-2 with in-pod OpenCode
1.17.11 (via a per-sandbox `chisel` reverse tunnel to the Gym model server) and run on the
Single Controller async GRPO loop (`examples/run_grpo_single_controller.py`).

The commands below run from the repository root on a login node, on Clariden (Alps) or HANGANG.

## Settings: `site.env`

On Clariden, runs go to the high-priority partition with QoS `highprio2` (account `infra01`), the
readable copy of the container image has to be named, and the stack clones must be kept off `$HOME`.
A ready-made `site.env` for this experiment is versioned next to this README. **It is not read from
here** — `sites/load.sh` only ever sources `site.env` in the *repository root*, the path is hardcoded,
and a missing file is skipped silently with no warning. Copy it into place once:

```bash
cp experiments/swe_terminal_tool_use/site.env site.env
```

The root copy is gitignored, which is why the reference copy lives here. `PROJECTS_DIR` is per-user:
the committed value is a directory of your own (`$USER`) in the `infra01` store.

If you would rather not use the file, prefix the launch with the same four variables. Either way,
launch through `run.sh`: it resolves `PARTITION` from `RUN_PARTITION`, whereas a direct
`backends/nemo-rl/launch.sh` call does not and would land on `DEFAULT_PARTITION` (`normal` on Alps).
Note too that `experiments/long-context/launch-*-ctx.sh` *overwrite* `SBATCH_EXTRA` with their own
flags, dropping `--qos=highprio2`; add it through `SBATCH_MORE` if you use those launchers.

## 1. Prerequisites

Once per user:

- **OpenSandbox API key**, one line, in `~/.opensandbox_token`:
  ```bash
  install -m 600 /dev/null ~/.opensandbox_token && echo '<key>' > ~/.opensandbox_token
  ```
- **Registry credentials** for the private project holding the task images, one line
  `username:password`, in `~/.rl_registry_cred`:
  ```bash
  install -m 600 /dev/null ~/.rl_registry_cred && echo '<user>:<password>' > ~/.rl_registry_cred
  ```
- **Weights & Biases key**, for runs that log to W&B. See the header of `backends/nemo-rl/launch.sh`
  for where it is read from.
- **Access to `swiss-ai/apertus-common`**, a private repository that the setup clones for the SFT
  checkpoint. Either run `gh auth setup-git` once, or, if SSH to GitHub works, prefix the launch
  with:
  ```bash
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:swiss-ai/apertus-common.git.insteadOf \
      GIT_CONFIG_VALUE_0=https://github.com/swiss-ai/apertus-common.git
  ```
- **A `python3.12` on `PATH`** for the data preparation in step 2 (`uv python install 3.12` puts one
  in `~/.local/bin`). The login node's own `python3` is **3.6.15** on Clariden, which is too old for
  much of this repo's tooling — see the note in step 4.
- **The task store**: a copy of `harbor_verified_tasks`, one directory per campaign with the tasks as
  tarballs under `<campaign>/tasks/`. On Clariden it is
  `/capstor/store/cscs/swissai/infra01/datasets/swe_and_agentic_gym_datasets/harbor_verified_tasks`.
  On HANGANG it is at
  `~/projects/harbor_verified_tasks/capstor/store/cscs/swissai/infra01/datasets/swe_and_agentic_gym_datasets/harbor_verified_tasks`.

For the **128K** task file only, the KCP context-parallel sources are needed as well: run
`experiments/long-context/setup-kcp.sh` (it takes a `PYTHON312` variable; it used to hardcode
`/usr/bin/python3.12`, which does not exist on a Clariden login node) to get the KCP Megatron and
flash-linear-attention checkouts.

## 2. Prepare the data

Write the prepared tasks somewhere on `capstor` or `iopsstor`, **not under `$HOME`** — the 50 GB home
quota is easy to exhaust and a full `$HOME` stalls a run rather than failing it (see step 4):

```bash
DATA=/capstor/store/cscs/swissai/infra01/$USER/projects/task_datasets/harbor_verified
bash envs/prepare_harbor_verified_tasks.sh \
    /capstor/store/cscs/swissai/infra01/datasets/swe_and_agentic_gym_datasets/harbor_verified_tasks \
    "$DATA"
```

On HANGANG the store is under `~/projects/...` as listed in step 1.

This writes `tasks/<campaign>__<task>/`, `train.jsonl`, `validation.jsonl` and `task_names.txt` under
`$DATA`. It runs on the login node and needs only the standard library; nothing is pulled, because
every `task.toml` names digest-pinned images.

- The collector takes only the tasks a campaign's `tasks.csv` marks `keep`, and skips campaigns
  without a `tasks.csv`.
- Other knobs: `LIMIT` (0 = every task), `NUM_VALIDATION` (16), `SEED` (0), and `COLLECT_ARGS=--force`
  to extract every task again.
- Reruns are incremental: unchanged tasks are left alone, and tasks that left the store are removed.

## 3. Launch

```bash
DATA=/capstor/store/cscs/swissai/infra01/$USER/projects/task_datasets/harbor_verified
RUN=sft17903-harbor-verified-<name> JOB_TIME=12:00:00 \
WANDB_PROJECT=grpo-dev WANDB_ENTITY=apertus \
bash run.sh envs/harbor-verified-sft.yaml harbor_data_dir=$DATA
```

**The 128K variant cannot be launched through `run.sh` directly.** Use the wrapper beside this README:

```bash
RUN=<name> JOB_TIME=02:00:00 THINKING=low \
bash experiments/swe_terminal_tool_use/launch-128k-kcp.sh
```

It supplies the KCP environment (`MEGATRON_DIR` on the `rl-kcp` Megatron checkout, a `PIN_FILE` at that
commit, and a `CONTAINER_SPEC` with `fla-0.5.2` ahead of the image's copy) that
`policy.megatron_cfg.model_overrides.linear_attention_cp_impl: kcp` needs; bare `run.sh` loads the stock
Megatron-Bridge and dies ~7 min in with `linear_attention_cp_impl does not match a configurable field on
... Apertus2ModelProvider` (job 4093037). `THINKING` takes `low`, `medium` or `high`; `DRY_RUN=1` prints
the job without submitting. It asks for 32 nodes rather than 12.

### OpenCode 128K (32-node, 48-node, and 96-node)

`experiments/swe_terminal_tool_use/launch-128k-kcp.sh` hardcodes the Terminus-2 task file
(`envs/harbor-verified-sft-128K-context.yaml`), so use the dedicated OpenCode wrappers next to it
instead:

```bash
# 32-node (16 trainer + 16 vLLM)
RUN=sft17903-v0.3-harbor-128k-high-opencode-32n JOB_TIME=24:00:00 \
bash experiments/swe_terminal_tool_use/launch-128k-kcp-opencode-32n.sh

# 48-node (16 trainer + 32 vLLM)
RUN=sft17903-v0.3-harbor-128k-high-opencode-c1000-48n JOB_TIME=24:00:00 \
bash experiments/swe_terminal_tool_use/launch-128k-kcp-opencode-48n.sh

# 96-node (32 trainer + 64 vLLM, concurrency=4000, policy_model num_workers=16 — recommended)
RUN=opencode-128k-kcp-96n-32t64v-c4000-w16 JOB_TIME=12:00:00 SBATCH_EXTRA="--qos=highprio" \
bash experiments/swe_terminal_tool_use/launch-128k-kcp-opencode-96n.sh
```

All three set up the same KCP environment (`rl-kcp` Megatron commit + `fla-0.5.2` on `PYTHONPATH`) and
invoke `run.sh` on `envs/harbor-verified-sft-opencode-128K-context.yaml` (32n),
`envs/harbor-verified-sft-opencode-128K-context-48n.yaml` (48n), or
`envs/harbor-verified-sft-opencode-128K-context-96n.yaml` (96n `32t + 64v`, using
`experiments/long-context/recipes/code-sftv03-96n-32t64v.yaml`; pass
`TASK=envs/harbor-verified-sft-opencode-128K-context-96n-16t80v.yaml` for the `16t + 80v` layout) with
`env.nemo_gym.observability_enabled=true` (`OBSERVABILITY=false` to disable, `TASK=...` to override
the task file, `THINKING=low|medium|high`, `DRY_RUN=1` to inspect without submitting, and any
trailing arguments passed through as Hydra overrides).

**Caveat, both variants:** `~/.edf/<EDF>.toml` is a single shared file that `setup.sh` rewrites on every
launch, so the last setup wins — preparing a 16K run replaces the KCP `PYTHONPATH` with the stock one and
vice versa. A running job keeps the EDF it launched with, so only the next job is affected; re-run the
wrapper before relaunching at 128K if a 16K run was set up in between.

`DRY_RUN=1` shows the job without submitting it. On success, `run.sh` prints the job ID and the paths
of the training log, the metrics and the final weights. Any other setting can be overridden the same
way, e.g. `grpo.max_num_steps=50`.

Expect roughly **35–45 minutes per gradient step** at 128K with the settings in the task file, so size
`JOB_TIME` accordingly: a 12-hour job completed 16 steps. Startup alone (image staging, model staging,
Gym venv builds, Ray) takes 20–30 minutes before the first rollout.

## 4. Monitor

- **Training log**: `$SCRATCH/nemo-rl/slurm/<job id>-logs/ray-driver.log`. The driver's output is
  buffered, so step summaries can appear late. Grep it for `Total step time`, `Avg Reward` and
  `Collecting rollouts`. It is large — ~780 MB for a 12-hour run — so grep it, do not page it.
- **Buffer starvation**: when a step takes much longer than the ~13 min of actual training, the
  driver prints a `Buffer starvation diagnostics (long-tail root cause)` block. Read
  `trajectory_duration_s` there as **trajectory age in the replay buffer**, not generation time; it
  saturates at `max_trajectory_age_steps` × step time. For real generation cost, measure the
  trajectory files instead.
- **Trial results**: one `result.json` per trial under `$SCRATCH/nemo-rl/results/$RUN/harbor-jobs`.
  `exception_info.exception_type` says why a trial failed (`AgentTimeoutError`,
  `SandboxApiException`, …). Per-turn detail is in `.../<trial>/agent/trajectory.json`.
- **Rollout logging & checkpoints (Single Controller / OpenCode)**: `env.should_log_nemo_gym_responses`
  and `env.rollout_dir` are legacy `grpo.py` settings and are unused by Single Controller
  (`run_grpo_single_controller.py`). Instead, `launch-128k-kcp-opencode-*.sh` logs rollouts
  automatically via three active paths:
  - **`$SCRATCH/nemo-rl/results/$RUN/model-calls/*.capture.jsonl`** — full per-rollout model
    request/response captures (`env.nemo_gym.observability_enabled=true`, enabled by launcher default
    `OBSERVABILITY=true`).
  - **`$SCRATCH/nemo-rl/logs/$RUN/exp_001/gym_token_capture/`** — per-rollout token-ID captures and
    lineage (`token_capture.enabled: true`).
  - **`$SCRATCH/nemo-rl/results/$RUN/harbor-jobs/<YYYYMMDD>/`** — Harbor per-trial trajectories,
    agent logs, and verifier outputs (`harbor_jobs_dir`).
  - **Checkpoints**: saved every 5 steps to `$SCRATCH/nemo-rl/results/$RUN/step_<N>/` (`policy/`,
    `data_plane/`, `rollout_recovery.pt`, `training_info.json`; `save_optimizer: false`). Default
    `checkpointing.keep_top_k: 1` retains only the latest checkpoint — pass
    `checkpointing.keep_top_k=-1` (or a larger integer) to keep multiple checkpoints.
- **Analysis scripts must use `python3.11`** (or the `uv` `python3.12`). Clariden login nodes have
  `python3` = 3.6.15, which has no `datetime.fromisoformat`; a parser that returns `None` instead of
  raising will make every trajectory silently look empty.
- **Reading `trajectory.json`**: each `source: "agent"` step carries the agent's message *and* the
  resulting `observation` in one record. There are no separate observation steps, so you cannot pair
  agent → observation to split generation time from command-execution time. The `observation` is also
  where the agent's output-format failures show up (`Previous response had parsing error`); these
  never appear in `ray-driver.log`, so the driver log cannot tell you the format-failure rate.
- **Disk**: a 12-hour 128K run writes ~540 GB under `$SCRATCH/nemo-rl/results/$RUN`, ~265 GB of it
  `harbor-jobs` across ~28,000 trial directories. There is no scratch quota, but the inode count
  makes `find` over that tree take minutes. Prune old runs.
- **Watch `$HOME`** (`du -sh ~`) during a run. Harbor writes each trial's results **twice**: once to
  the configured `harbor_jobs_dir`, and once to `results/runs/` relative to the `harbor_agent`
  server's cwd, which is the Gym clone under `PROJECTS_DIR`. With `PROJECTS_DIR` on `$HOME` that
  second tree (plus core dumps) filled the 50 GB quota in under two hours on 2026-12-01; trials then
  failed to write with `OSError: [Errno 122] Disk quota exceeded`, the batch froze and the job hit its
  time limit with zero gradient steps. Keeping `PROJECTS_DIR` off `$HOME`, as the `site.env` here
  does, is what prevents it.
- **W&B**: project `grpo-dev` under `apertus`, with the run named `$RUN`. vLLM's engine stats
  (queue depth, KV-cache usage) go only to W&B, not to the driver log.
- **Sandbox cluster**: the OpenSandbox Grafana dashboard, linked from
  https://osb-ui.swissai.svc.cscs.ch/#metrics. It shows running and waiting sandboxes, image pulls
  and node memory. Its panels also explain most slowdowns: sandboxes waiting in `PodInitializing`
  are pulling images. Node memory spikes track image pulls, not pod working sets — reserved memory
  runs several times above actual use.

## 5. Clean up

A run's sandboxes live at most `sandbox_ttl_s` (1 h in `harbor-verified-sft.yaml`, 6000 s in the 128K
file). To delete those a cancelled or finished run leaves behind, by the run's label:

```bash
printf 'sandbox:\n  opensandbox:\n    connection:\n      domain: https://opensandbox-gvisor.breithorn.svc.cscs.ch\n      api_key_file: %s\n' \
    $HOME/.opensandbox_token > $SCRATCH/opensandbox-connection.yaml
GYM=$PROJECTS_DIR/nemo-rl-apertus2/3rdparty/Gym-workspace/Gym
VENV=$SCRATCH/nemo-rl-apertus2/gym-venvs/responses_api_agents/harbor_agent/.venv
PYTHONPATH="$VENV/lib/python3.12/site-packages:$GYM" python3.12 \
    "$GYM/nemo_gym/sandbox/providers/opensandbox/cleanup_sandboxes.py" \
    --connection-config $SCRATCH/opensandbox-connection.yaml --run-id $RUN --user rl-infra --reap
```

Without `--reap` it only audits. Note that `$VENV/bin/python` is a **dangling symlink on a Clariden
login node** — it points at the container's `/usr/bin/python3.12` — which is why the command above
uses the `uv`-installed `python3.12` with the venv's `site-packages` on `PYTHONPATH` instead.

## Comments

### The launch arguments

Config overrides, after the task file:

| Argument | Why it is on the command line |
|---|---|
| `harbor_data_dir=$DATA` | Required, `???` in the task file. The tasks prepared in step 2. A per-user path, and the container's `HOME` is not yours. |

Environment variables, read by `run.sh` and `backends/nemo-rl/launch.sh` rather than the task file:

| Variable | Why |
|---|---|
| `RUN=sft17903-harbor-verified-<name>` | The run's name: the Slurm job, the W&B run, the output directories, and the `run` label on its pods. Without it, `run.sh` uses the task file's name and a timestamp. |
| `JOB_TIME=12:00:00` | The job's time limit. The default is 5 hours, which is not enough to reach a useful number of steps at 128K. |
| `WANDB_PROJECT=grpo-dev` | Logs the run to Weights & Biases, in this project. Without it, nothing goes to W&B. |
| `WANDB_ENTITY=apertus` | The W&B team the project belongs to. |
| `EXCLUDE_NODES=<node>` | Keeps a node with a faulty GPU out of the job. HANGANG used `node1903`; on Clariden the names are `nidXXXXXX`. Leave it out unless a node is known bad. |
| `RECIPE=recipes/<recipe>.yaml` | Replaces the recipe the task file names in `defaults:`. |

### Defaults in the task file

These used to be passed at launch and are now set in the task files. The two files differ, so both
columns are given.

| Setting | `harbor-verified-sft.yaml` (16K) | `...-128K-context.yaml` | `...-opencode-128K-context-48n.yaml` |
|---|---|---|---|
| Script | `run_grpo_nemo_gym.py` | `run_grpo_nemo_gym.py` | `run_grpo_single_controller.py` |
| Nodes | 12 | 32 | 48 (16 trainer + 32 vLLM / 128 engines) |
| `grpo.num_prompts_per_step` | 192 | 192 | 192 |
| `policy.train_global_batch_size` | 1536 | 1536 (= 192 × 8 generations, required by `force_on_policy_ratio`) | 1536 (= 192 × 8 generations) |
| `policy.max_total_sequence_length` | 16384 (from the recipe) | 131072 | 131072 |
| Async buffer / staleness | `async_grpo.max_trajectory_age_steps: 4` | `async_grpo.max_trajectory_age_steps: 4` | `async_rl.max_inflight_prompts: 240`, `max_buffered_rollouts: 960` |
| `checkpointing.save_period` | 20 | 5 | 5 |
| `grpo.val_period` | 0 (`val_at_start`/`val_at_end` false) | 0 | 0 (Single Controller has no validation loop) |
| `harbor_agent.concurrency` | 1600 | 1600 | 1000 |
| Agent harness / turn limit | Terminus-2, `max_turns: 30` | Terminus-2, `max_turns: 150` | OpenCode `1.17.11` (mounted binary + `chisel` tunnel), `opencode_timeout_sec: 2340` |
| `harbor_agent_max_timeout` | 1800 s | 3600 s | 2400 s |
| `sandbox_ttl_s` | 3600 | 6000 | 6000 |

For a training run, turn validation on: `grpo.val_period=10 grpo.val_at_start=true
grpo.val_at_end=true`. `checkpointing.enabled=false` for a throwaway test. A run resumed from a
checkpoint saved with `save_optimizer: false` starts with a fresh optimizer.

The task file also sets the recipe and where your credentials are read from:

| Setting | Default | To change |
|---|---|---|
| Recipe | 16K: `defaults: ../recipes/apertus2-chonk-sft17903-v0.3-vllm-adamw-tools.yaml`. 128K: `defaults: ../experiments/long-context/recipes/code-sftv03-32n.yaml`. Both on SFT checkpoint chonk-lc-131k-v0.3 `iter_0017903` | `RECIPE=recipes/<recipe>.yaml` at launch, e.g. `apertus2-chonk-sft18315-v0.2-vllm-adamw-tools.yaml` for v0.2 `iter_0018315` |
| Registry credentials | `registry_cred_file: ${oc.env:RL_USER_HOME}/.rl_registry_cred` | `registry_cred_file=<path>` |
| OpenSandbox API key | `…connection.api_key_file: ${oc.env:RL_USER_HOME}/.opensandbox_token` | `env.nemo_gym.sandbox.opensandbox.connection.api_key_file=<path>` |
| System prompt | `envs/apertus2-system-high.json` (thinking-high) | `policy.system_prompt_file=…/envs/apertus2-system.json` for thinking-medium — see the known issues below |

`HOME` inside the container is not yours, so `run.sh` exports your `HOME` as `RL_USER_HOME` for the
task file. Both credential files hold secrets and stay out of the repository.

The task files also set the fixes that runs need:

- `harbor_agent.concurrency: 1600`, the number of trials, and so pods, in flight at once. The
  commented-out default is one per rollout in the batch. **1800 overloads the OpenSandbox control
  plane**: ~1,990 failed creates, 480 HTTP 503 on delete, ~200 pod evictions, ~1,500 connection
  errors. 1600 on 24 k8s nodes gave 1,014 HTTP 503, 288 start timeouts, 22 tmux failures and 1
  eviction over 12 hours — not clean, but it does not stop a run.
- `sandbox.opensandbox.connection.use_server_proxy: false`. Gym's `opensandbox.yaml` sets it to
  `true`, which sends every command through the OpenSandbox server. At about 190 sandboxes that
  server answered "no available server"; `false` goes through the ingress gateway instead.
- `resource_requests: {cpu: 0.5, memory_mib: 2500, disk_gib: 0.5}`. Without `disk_gib` the storage
  *request* defaults to the *limit* (`storage_mb`, 10–32 GiB) and the sandbox nodes run out of
  reservable storage. `memory_mib: 2500` comes from `terminus2-verified-1k`. A Gym patch raises any
  limit that would fall below its request.
- `policy.megatron_cfg.env_vars.PYTORCH_CUDA_ALLOC_CONF: "expandable_segments:True"`, against
  training running out of GPU memory from allocator fragmentation.

The 128K file additionally needs `context_parallel_size: 16` with
`model_overrides.linear_attention_cp_impl: kcp`, and NeMo-RL patch
`0057-fix-megatron-the-HF-import-applies-megatron_cfg.mode.patch`, which makes the HF → Megatron
import apply `megatron_cfg.model_overrides`. Without that patch the import fails `finalize()`'s CP
check: `linear_num_key_heads // tensor_model_parallel_size (28) must be a multiple of
context_parallel_size (16)`.

### Limits per trial

- **Context**: one budget for the whole trajectory, `policy.max_total_sequence_length`, which becomes
  vLLM's `max_model_len` and Terminus-2's `max_input_tokens`. A trial that runs out ends with
  `ContextLengthExceededError` and keeps its reward, usually 0. The SWE campaigns hit it most. Each
  turn generates at most `policy.generation.max_new_tokens` (6144).
- **Time**: from each task's `task.toml`: agent timeout (capped at `harbor_agent_max_timeout`),
  verifier timeout (capped at 1200 s), and environment start timeout, multiplied by
  `harbor_environment_build_timeout_multiplier` (5) to cover a pod's wait for its image. The cap is
  only a ceiling and cannot *raise* a task's own limit: ~986 of 10,810 tasks give the agent 120 s and
  another ~399 give 300 s, so those are near-certain zeros.

### Known issues, as of the first run that trained (job 4083550, 2026-12-02)

That run (128K, 32 nodes, 12 h) completed **16 gradient steps**, ending on the Slurm time limit rather
than a crash, with `Avg Reward` rising 0.0130 → 0.0269 and generation KL error flat at 0.0019.
Everything above about `$HOME`, concurrency and CP-16 is what it took to get there. What it then
showed, measured over 124 sampled trajectories (4,505 agent turns):

1. **84% of agent turns are wasted on answer-format failures.** Only 739 of 4,505 turns produced a
   real command result; the other 3,766 came back `Previous response had parsing error`. The token
   shape confirms it: median 140 completion tokens against 7,123 prompt tokens per turn, i.e. the
   model re-reads a growing transcript of its own failures and generates almost nothing. Untested
   fix: the thinking-high frame (`envs/apertus2-system-high.json`) is the suspect; try
   `envs/apertus2-system.json` (medium), which earlier v0.2 runs used.
2. **Rollout supply, not training, is the limit — and more vLLM nodes is the wrong fix.** From step 5
   on, every step trained on maximally stale data (`Avg Trajectory Age: 4.00`, the configured
   ceiling) with the buffer at 87–140 against the 192 needed. Steps took ~35 min of which only
   ~13 min was training. But since ~84% of generated tokens are discarded, extra inference capacity
   mostly buys more discarded tokens; fix (1) first and re-measure before changing node counts.
3. **Trial outcomes are bimodal.** Of 40 random trials, ~1/3 died at a single step (tmux failures,
   start timeouts, 503s) and ~1/2 ran to 28–67 turns, with almost nothing in between — so no trial is
   finishing early by succeeding.
4. **~254+ trials fail with `Failed to start tmux` (exit 127)** across four terminal-task campaigns
   (FACET-Terminal-Tasks-6k, endless-terminals, Terminal-Lego-15k, SETA-Env); those images seem to
   lack tmux. Rollouts are masked, so training is not poisoned, but the data is lost.

### Successful 48-node 128K OpenCode run (job 4171325, 2026-12-13)

The first long OpenCode run at 128K (`sft17903-v0.3-harbor-128k-high-opencode-c1000-48n-refitfix-24h`,
Clariden Slurm job `4171325`, W&B https://wandb.ai/apertus/grpo-dev/runs/fn2vgdik) ran for
**13 h 01 min** (`2026-12-13 18:20` – `2026-12-14 07:22`) and completed **20 gradient steps**
(`3,840` prompt groups, `293,083,567` valid tokens), saving checkpoints every 5 steps through `step_20`.

- **Config & layout**: `envs/harbor-verified-sft-opencode-128K-context-48n.yaml` on
  `experiments/long-context/recipes/code-sftv03-48n.yaml` (`48` GH200 nodes: 16 Megatron trainer nodes
  `TP1 PP2 EP16 CP16` with `linear_attention_cp_impl: kcp` + DeepEP flex dispatcher, 32 vLLM FP8
  generation nodes `TP1 EP4`), launched via `run.sh` with the KCP `MEGATRON_DIR`/`PIN_FILE`/`CONTAINER_SPEC`
  setup above and `env.nemo_gym.observability_enabled=true` (`DRIVER_RETRIES=2`).
- **Key hyperparameters**: `thinking: high` (`envs/apertus2-system-high.json`), `max_total_sequence_length: 131072`,
  `max_new_tokens: 6144`, `concurrency: 1000`, `async_rl.max_inflight_prompts: 240`,
  `async_rl.max_buffered_rollouts: 960`, AdamW `lr: 1.0e-6` (min `5.0e-7`), `wd: 0.01`, `kl_coef: 0`,
  TIS cap `2.0`, `clip: 0.2/0.2`, dual-clip `3.0`.
- **Outcome vs Terminus-2**: Switching to OpenCode eliminated the 84% Terminus-2 parsing-error
  bottleneck. Across `35,782` collected rollouts (`step_00`..`step_20`), mean rollout reward rose from
  **`0.1430`** (`step_00`) to **`0.2448`** (`step_16`) and **`0.1824`** (`step_20`) — roughly 10× the
  Terminus-2 reward level in job `4083550`.
- **Termination**: After saving `step_20`, `SingleController` stopped responding to health pings
  (`SingleController ping failed after 60s unresponsive`) and exhausted `DRIVER_RETRIES=2` at 13 h 01 min.
- **Staged R2 expert**: `/capstor/store/cscs/swissai/infra01/apertus-2-expert-staging/experts-r2-2026-12-16/swe-coding__sft17903-v0.3-harbor-128k-high-opencode-step20/`
  (includes `ckpt_megatron/step_20/`, verified BF16 HF `ckpt/`, `prompts/`, and `rollouts/step_00..20.jsonl`
  + raw `original/{model-calls,harbor-jobs}/`). Note for HF conversion of Megatron DCP checkpoints
  trained with DeepEP: run `convert_megatron_to_hf.py` against a temporary config view with
  `moe_enable_deepep: false` and `moe_flex_dispatcher_backend: null`, and make sure any symlink view
  of `iter_0000000/` includes hidden dotfiles (`.metadata`).

### 4K–6K OpenSandbox concurrency scaling experiments (jobs 4264872–4266452, 2026-12-22)

Scaling 12-node 16K-context OpenCode runs (`envs/harbor-verified-sft-opencode.yaml`,
`num_prompts_per_step=192`, `num_generations_per_prompt=8`, `highprio`, 2 h limit) from 1K to 4K–6K
concurrent OpenSandbox pods required two Gym patches and tuning the async-RL inflight/staleness
limits:

- **Gym patches**:
  - `0068-fix-harbor_agent-use-async-Ray-actor-pool-for-rollou.patch`: replaces per-rollout Ray tasks
    with a pooled set of `min(64, max(8, concurrency // 16))` (`64`) async `HarborRunnerActor`
    processes across the 12 nodes, eliminating `worker_pool.cc:600` Ray worker startup timeouts.
  - `0069-fix-opensandbox-throttle-creates-and-recover-orphan-.patch`: recovers or deletes pods
    created before a post-create `Get endpoint ... HTTP 503` error (reconnect via
    `_connect_after_create()`, else `DELETE /v1/sandboxes/{id}` before retrying) and adds
    process-wide `max_concurrent_creates` + `initial_jitter_s`. All 10 `envs/harbor-verified-sft*.yaml`
    configs now set `max_concurrent_creates: 6` (`6 × 64 = 384` cluster-wide concurrent creates) and
    `initial_jitter_s: 5.0`.
- **Launch pattern** (example for the 6K run `4266452`):
  ```bash
  RUN=opencode-16k-12n-c6000-inflight1125 \
  JOB_TIME=02:00:00 PARTITION=highprio SBATCH_EXTRA="--qos=highprio" \
  bash run.sh envs/harbor-verified-sft-opencode.yaml \
    harbor_data_dir=/capstor/store/cscs/swissai/infra01/kpitas/projects/task_datasets/harbor_verified \
    env.nemo_gym.harbor_agent.responses_api_agents.harbor_agent.concurrency=6000 \
    async_rl.max_inflight_prompts=1125 \
    async_rl.max_buffered_rollouts=2250 \
    ++env.train_off_head=true \
    env.nemo_gym.observability_enabled=false \
    ++policy.generation.vllm_kwargs.max_num_seqs=256 \
    ++env.nemo_gym.sandbox.opensandbox.create.health_check_poll_s=5.0 \
    ++env.nemo_gym.sandbox.opensandbox.create.health_check_poll_jitter=0.25
  ```
- **Results across runs**:
  - **`4264872`** (`concurrency=4000`, `max_inflight_prompts=500`, before patch `0069`): confirmed
    `0` Ray worker timeouts with `64` actors, but the unthrottled 4K burst caused `36,765` HTTP
    503/500 errors (`20,189` create retries) and leaked `~3,650` orphan pods (`6,304` Running on OSB
    vs `~2,650` real active rollouts).
  - **`4265362`** (`concurrency=4000`, `max_inflight_prompts=500`, with patch `0069`): eliminated
    the pod leak and cut HTTP 503s by 99.5% (`170` total, `0` create retries, `0.7%` `infra`
    failures). Showed that steady-state active pods under `max_inflight_prompts=500` settle at
    **`~2,650`** (`~5.3 / 8` active siblings per inflight prompt) because faster generations finish
    and tear down their pods while slower siblings hold the prompt slot until all 8/8 finish.
  - **`4265802`** (`concurrency=4000`, `max_inflight_prompts=750`, `max_buffered_rollouts=1500`):
    locked steady-state active pods right at **`~4,000`** (`3,916–4,050` Running, zero pod leak) and
    completed **7 gradient steps** in 1 h 04 min (Step 2: `333 s`, Step 7: `112 s`, `13,213`
    finished rollouts). *(Note: a late-run `model_tunnel` `GET /health ... signal: killed` `infra`
    spike appeared around Steps 3–7 and is still open to investigate.)*
  - **`4266452`** (`concurrency=6000`, `max_inflight_prompts=1125`, `max_buffered_rollouts=2250`):
    achieved **`4,298` Running + `62` Pending** (`4,360` active pods) rather than `6,000` because
    `rollout/inflight` was capped at **`960`** (`5 × 192`) by
    `async_rl.sampler.max_staleness_versions=4` (`(max_staleness_versions + 1) × num_prompts_per_step = 960`
    across `inflight + buffered`), draining to `744` while Step 1 executed.
- **Proposed change to hold stable 6K concurrency** (keep `harbor_agent.concurrency=6000`,
  `async_rl.max_inflight_prompts=1125`, `async_rl.max_buffered_rollouts=2250`):
  1. **Minimal 1-flag change**: set **`async_rl.sampler.max_staleness_versions=7`** → raises the
     window to `(7 + 1) × 192 = 1,536` prompts so `rollout/inflight` stays pegged at `1,125`
     (`~6,000` active pods) even with 1–2 steps buffered *(tradeoff: allows rollouts up to 7 weight
     versions stale instead of 4)*.
  2. **Preserve `max_staleness_versions=4`**: raise **`grpo.num_prompts_per_step`** from `192` →
     **`256`** (or `320`) → `(4 + 1) × 256 = 1,280` (or `1,600`) prompts inside the 4-version
     staleness window without increasing off-policy staleness.

### 96-node 128K OpenCode scaling & `policy_model` `num_workers=16` experiments (jobs 4268322, 4269269, 4269781, 2026-12-22–23)

Scaling 128K-context OpenCode runs (`192` prompts/step × `8` gens; `52.08` steps = 1 pass over 10K
tasks) to 4K–5K concurrency exposed a single-core `policy_model` proxy bottleneck (`60–110 s` stalls
under `num_workers=1`) and allowed us to measure the optimal trainer/vLLM split across 48–96 nodes:

- **Key fix (`num_workers=16`)**: setting
  `env.nemo_gym.policy_model.responses_api_models.vllm_model.num_workers: 16` eliminated the
  `policy_model` proxy stalls (`0 / 4,576` stalled short calls vs `235 / 3,011` with `num_workers=1`),
  kept vLLM GPUs pegged at `90–100%`, and raised valid training samples per step up to `9×`.
- **Scaling comparison (all with `num_workers=16`, `health_check_poll_s=5.0`, `max_staleness_versions=8`)**:

  | Config (`T + V`) | Nodes | Conc. | SB / vLLM GPU | Status / Job | Rollout Health | Bottleneck | Steady Step Time | Est. 10K Tasks (1 pass) | Est. Node-Hours / 10K |
  |---|---:|---:|---:|---|---|---|---:|---:|---:|
  | **`16 + 32`** (`DP=2`) | 48 | 5,000 | 39.1 | Measured (`4268322`) | `44%` timeout (saturated) | vLLM | ~32–35 min | ~28–30 h | ~1,390 |
  | **`16 + 80`** (`DP=2`) | 96 | 5,000 | 15.6 | Measured (`4269269`)* | `74% ok`, `12%` timeout | Trainer | ~18–24 min* | ~17–21 h | ~1,820 |
  | **`32 + 64`** (`DP=4`) | 96 | 4,000 | 15.6 | **Measured (`4269781`)** | **`77.6% ok`, `0.5%` infra** | Trainer (`0s` gen wait) | **9.2–10.9 min** | **~8.5–10.0 h** | **~880** |
  | **`48 + 80`** (`DP=6`) | 128 | 5,000 | 15.6 | Projected | ~74–78% ok | Balanced (`T ≈ V`) | ~6.8–7.5 min | ~6.5–7.0 h | ~860 |

  *\*`4269269` measured steady rollout rate (`25.8` prompt groups/min) and Step 1 trainer (`14.2 min` at
  `22M` tokens); steady-state step time is scaled to the `70–98M` tokens/step observed in `4269781`.*
- **Verified 96-node `32 + 64` result (job `4269781`, 2 h limit)**:
  - Completed **8 gradient steps** (`2,679` 8/8 prompt groups, `23,179` rollouts) with **`0.0 s`
    `exposed_generation`** on Steps 4–8, **`0` stale evictions**, `lag` stabilized at `6`, and `0`
    lingering OpenSandbox pods on timeout.
  - Steady-state steps (`70–98M` tokens, `1,212–1,425` valid samples) averaged **`10.85 min/step`**
    across Steps 2–8 and **`9.20 min/step`** on settled Steps 7–8 → **`~8.5–10.0 h`** wall-clock for
    1 pass over 10K tasks (half the node-hours of `16 + 80`).
  - **Rollout breakdown**: `77.6% ok`, `19.4% agent_timeout`, `2.2% context_overflow`, `0.5% infra`,
    `0.3% verifier_timeout`. All SWE datasets achieved **`92–98.4% ok`** (`0.0%` timeouts); nearly
    all `agent_timeout`s came from 4 terminal datasets with short per-task `agent.timeout_sec` limits
    (`FACET-Terminal-Tasks-6k` at `120 s` alone was `99.9%` timeout = 57% of all timeouts;
    `endless-terminals` at `300 s` was `73.9%`; `Recursive-Task-Synthesis` and `Terminal-Lego-15k`
    at `600–900 s` were `39–44%`).
- **Why `32 + 64` wins over both `16 + 32` and `16 + 80`**:
  - On `16 + 32` (`48n`, `c5000`), `39.1` sandboxes/vLLM-GPU oversubscribes vLLM, inflating queue wait
    (`ttft p90=117 s`), thrashing KV prefix caches, and causing `44%` timeouts.
  - Keeping `~15.6` sandboxes/vLLM-GPU (`c5000` on `80v` or `c4000` on `64v`) drops latency 10–13×
    (`p50 ~5.4 s`, `p90 ~26–27 s`), pushing rollout rate to `~0.32–0.36` prompt groups/min per vLLM node.
  - On `16 + 80`, `80` vLLM nodes outrun `16` trainer nodes (`DP=2`) by ~2×, leaving generation buffered
    while training takes `~18–24 min/step` on steady-state `70–98M`-token batches. Moving `16` nodes
    from vLLM to the trainer (`32 + 64`, `DP=4`) keeps `exposed_generation = 0.0 s` while halving
    wall-clock time and node-hours per 10K tasks.
- **Config files**: `experiments/long-context/recipes/code-sftv03-96n-32t64v.yaml`,
  `envs/harbor-verified-sft-opencode-128K-context-96n.yaml` (`32t + 64v`, default),
  `envs/harbor-verified-sft-opencode-128K-context-96n-16t80v.yaml` (`16t + 80v`), and
  `experiments/swe_terminal_tool_use/launch-128k-kcp-opencode-96n.sh`.
