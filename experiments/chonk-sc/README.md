# Apertus 2 Chonk agent RL on Alps: runs V and OV (step 0, run OV, long context)

**New here? Start with `TESTING.md`**: prerequisites, commands and expected results of runs V and OV at 64K.
**`PORTING.md`**: which pieces to take for another model, task set, cluster or harness.
This README is the full reference. The small-scale experiments that led here (runs A, B, S, O and W on GSM8K,
the Harbor micro-tasks and SWE-Lego; `experiments/token-capture-test/`, `token-capture-sc/`, the standalone
`harbor-capture-sc` runs and the `osb-reach` network probes) are kept in git tag `chonk-sc-harbor025-full-2026-12-02`.

Run V trains Chonk with Terminus-2 on Kostas' verified Harbor tasks through the Gym entrypoint (`../../run.sh`). Run
OV puts OpenCode inside each OpenSandbox pod and trains through `examples/run_grpo_single_controller.py` (the
Single Controller, SC), whose token capture at the model endpoint records the token ids of an in-pod agent; vLLM DP
per node through NVIDIA-NeMo/RL#2517 (feasibility analysis `research/reports/2026-11-04-chonk-single-controller-feasibility.md`,
workspace).

| File | What |
|---|---|
| `check.sh`, `check.py` | step 0: static checks on the login node (no GPU, no sbatch) |
| `run-b-harbor-sc.yaml`, `run-s-sft.yaml` | run OV's first overlays: the SC block with token capture; the SFT model, pod labels, credentials by file |
| `run-v.sh`, `run-v-24k.sh` | run V: Terminus-2 on Kostas' verified tasks, Gym entrypoint (not SC), 24k on 20 nodes; `CTX=65536`: long context |
| `run-agent-v.sh`, `run-agent-v.yaml`, `run-ov.yaml` | run OV: OpenCode in the pod on run V's verified tasks, SC + token capture, 24k on 20 nodes; `CTX=65536`: long context |
| `common.sh` | config composition, the long-context profile of runs V and OV, and the clone / Gym checks, shared by the scripts |
| `slim_harbor_jobs.py` | after a run: shrinks the Harbor trial dirs (TESTING.md, "Where the results are") |

SC block (`run-b-harbor-sc.yaml`): `async_rl` sampler `in_order` with lookahead 0 (synchronous), one chunk per
step (`min_groups_for_streaming_train` = `max_inflight_prompts` = `max_buffered_rollouts` =
prompts per step), TransferQueue data plane with 24 storage units (`${mul:2, num_nodes}` from
`grpo_math_1B.yaml`), generation fleet health off (its rebuild path ignores vLLM DP,
`weight_sync/membership.py`), validation and checkpointing off, stall watchdog `abort`,
`DRIVER_RETRIES=0` (SC writes no `train_data_step*.jsonl`, so `driver_retry.sh` would not retry).

## Daint

```bash
cd ~/rl-infra                                  # this branch: chonk-sc-harbor025
export SCRATCH=/iopsstor/scratch/cscs/$USER    # Daint: $SCRATCH is /ritom/..., which the EDF does not mount
export ACCOUNT=csstaff                         # run.sh / run-harbor-osb.sh default to infra01
```
On Clariden neither export is needed (`ACCOUNT` as usual). Partition defaults to `normal` in both launchers.

## Step 0: `check.sh`

```bash
bash experiments/chonk-sc/check.sh             # run OV (RUNS=ov, the default), with run-agent-v.sh's env
```
- **(b) NeMo-RL clone** (`$NEMO_RL_DIR`, default `~/projects/nemo-rl-apertus2`): the pinned PRs
  (#5, #1, #2517@05db6ab36, #8) are ancestors of HEAD; #2517 removed the assert "vLLM async_engine
  has some issues when using DP inside vLLM" (plain f196 `vllm_generation.py:191-199`) and added
  `workers_per_vllm_instance` (DP-aware `rank_prefix` in `init_collective`) and
  `data_parallel_external_lb` (`vllm_worker.py`); f196's newer code survived the `-Xtheirs` merge:
  `_refit_leader_workers`, `get_dp_leader_worker_idx`, `refit_timeout_s`,
  `membership.shard_prefixes`, `setup_token_capture` in `vllm_generation.py`,
  `weight_sync/collective_weight_synchronizer.py`. Markers chosen from the diff of #2517 against its
  merge base d9506f7dc and of f196 against the same base. Reference: the merge reproduced from the
  local commits (f196 + PRs + `backends/nemo-rl/patches` + `apertus2/patches/nemo-rl`) changes
  `vllm_generation.py` / `vllm_worker.py` against f196 by +9 -19 / +33 -19 lines; check.sh prints a
  note if the cluster clone differs. In that merge #2517 also replaces f196's
  `resolve_distributed_executor_backend` (`uni` for EP > TP) with its inline choice (`mp`); the
  legacy Chonk runs (5184052) ran with the same code.
- **(c) Gym checkout** (runs V and OV): `setup-gym.sh` has applied the current `patches/gym` set (its stamp
  matches), Gym patch 0014 (`harbor_model_base_url` / `base_url_for_run`: without it capture records
  nothing and every row is rejected, job 5236016), 0015 (`_should_mask`, capture-aware masking),
  `nemo_gym/token_id_capture`, the OpenSandbox configs (patches 0006-0009). Fix:
  ```bash
  bash backends/nemo-rl/apertus2/setup-gym.sh
  ```
  One checkout serves every run of the clone (main's tasks, Rob's harbor runs, runs V and OV).
- **(a) configs**: writes `$SCRATCH/chonk-sc-check/run-ov.yaml` exactly as `run-agent-v.sh` does
  (`run-harbor-osb.sh` → `[recipe, task copy, run-b-harbor-sc.yaml, run-s-sft.yaml, opencode-sc.yaml,
  tunnel-sc.yaml, run-agent-v.yaml, run-ov.yaml]`), then `check.py` runs the clone's own code:
  `load_config` (`/opt/nemo-rl/...` read from the clone), the overrides `launch.sh` appends
  (`cluster.num_nodes=<the recipe's> cluster.gpus_per_node=4 checkpointing.checkpoint_dir=... logger.log_dir=...`,
  then run-agent-v.sh's overrides and any you pass), `MasterConfig(**config)` (pydantic validators, e.g. stall timeout >
  rollout timeout), the entrypoint's `async_grpo: null` / `data_plane.enabled` checks,
  `validate_single_controller_config` (batch equality, min_groups, buffer capacity, checkpoint
  metric, capture vs. advantages, wrong-path rollout_failure block, ...), and the config-only checks
  of `setup_single_controller` (validation off, `use_multiple_dataloader`, capture needs Gym +
  vLLM + async_engine, non-colocated), replicated because that function needs Ray and the
  tokenizer. Then it prints the resolved values and checks them against the plan. With `yq` it also
  runs `preflight.sh` as `launch.sh` will.

Python: `CHECK_PYTHON`, else a venv `$SCRATCH/chonk-sc-check/venv` built on first use from a Python
>= 3.12 on PATH (on the login nodes `python3.14`, tried first) with `omegaconf==2.3.1 hydra-core==1.3.2 pydantic==2.13.5 pyyaml` (the clone's
`uv.lock` versions; pip needs PyPI). Packages the config modules import but the venv lacks (torch,
ray, transformers, vllm, ...) are replaced by inert stubs and listed (`note stubbed`), with
`__version__` from the clone's `uv.lock`; the validators themselves are pure pydantic/config code.
For a run without stubs, use the image (optional, not tried):
`srun -A $ACCOUNT -p debug -N1 -t 00:10:00 --environment=nemo-rl-apertus2 env CHECK_PYTHON=/usr/bin/python3.12 bash experiments/chonk-sc/check.sh`.
Exit code non-zero on any FAIL; `WARN` lines (SFT export / Harbor tree missing) do not fail.

## Setup and credentials (runs V and OV)

`run-agent-v.sh` runs, on the login node and before the queue wait (`../../run.sh` does the setup and model staging
for run V, whose recipe has `sft_export`):

- `setup.sh` with the apertus-common overlay (`PYDEPS_APERTUS2`, overlay `pydeps-apertus2`) into an EDF of its own
  (`~/.edf/nemo-rl-apertus2-sft.toml`, `SFT_EDF_NAME`): setup.sh bakes the overlay into the EDF, and a
  shared EDF would change under queued jobs of the other runs. It clones `swiss-ai/apertus-common`,
  a private repository, over SSH (`git@github.com:...`, `APERTUS_COMMON_URL` overrides): your SSH key on
  Clariden needs access to it.
- `experiments/grpo-chonk/stage_model.sh` to `$SCRATCH/models/<checkpoint>` (`SFT_CKPT` v0.1:
  `chonk-lc-16k-v0.1-ep1-iter_0019374`, v0.2: `chonk-lc-16k-v0.2-iter_0018315`): shards
  linked to `/capstor`, small files copied, the modeling code from hfconverter added and
  `config.json` given its `auto_map`.
- the Gym and NeMo-RL clone checks of step 0 (`common.sh`).

**Pull credentials.** The task images on rl-registry are private (the verified tasks' images; `swe_lego_v05_1` since
about 2026-10-29: anonymous pulls get a 401, job 5317993: all pods Pending). Both launchers therefore need `RL_REGISTRY_CRED_FILE`
(default `~/.rl_registry_cred`), a Harbor robot account with pull access as a single `name:password` line, chmod 600.
Gym patch 0013 (`image_auth_file`) reads that file when it creates a sandbox, and 0031 (`image_auth_registry`) sends the credentials only to `rl-registry.swissai.svc.cscs.ch`.
So the password is neither in the config nor in the logs, and never goes to Docker Hub.
Check the account first: `bash experiments/osb-reach/registry_check.sh`. Its line `4. C ... manifest with token -> HTTP 200`
means the account can pull. The token request returns 200 even for wrong credentials.

## Run OV: OpenCode on the verified tasks (`run-agent-v.sh AGENT=opencode`)

Run V's tasks (`../../envs/harbor-verified-sft.yaml`: Kostas' verified tasks, separate verifier pods, images from
rl-registry with the credentials file, gateway, create deadline 1200 s, infra rollouts masked) with OpenCode in each
pod instead of Terminus-2. OpenCode only makes HTTP calls, so its tokens come from Gym's token capture, which only
the SC entrypoint turns on: the run goes through `run-harbor-osb.sh` with `examples/run_grpo_single_controller.py`,
not run V's Gym entrypoint. Layout of `run-v-24k.sh`: 24576 tokens, 20 nodes (16 trainer EP32 + 4
vLLM), packing micro-batches of 24576 tokens, `VLLM_ALLOW_LONG_MAX_MODEL_LEN`; `CTX=16384` takes the 12-node recipe.
8 prompts x 8 rollouts, at most 64 sandboxes (`SANDBOXES`), synchronous (lookahead 0; run V's age 2
has no counterpart here). Config: task copy + `run-b-harbor-sc.yaml` `run-s-sft.yaml`
`../harbor-capture-sc/opencode-sc.yaml` `tunnel-sc.yaml` `run-agent-v.yaml` `run-ov.yaml` (`common.sh`
`agent_v_overlays`), plus the launcher's overrides (`agent_v_args`). OpenCode runs in the task image's WORKDIR
(`opencode_workdir` unset: the repository lives in `/testbed`, `/workspace/<repo>`, `/app/<repo>`, `/home/<repo>`, ...
depending on the task), ended at 1740 s under Harbor's 1800 s cap. OpenCode and chisel come from the read-only mounts
Breithorn puts into every sandbox (`/opt/rl-tools/<name>/<version>/`, Gym 0047): nothing is uploaded, setup only checks
that they are there and logs their `--version`. The chisel client on the node is `$CHISEL_DIR`'s linux arm64 binary. Harbor trial dirs and the model-call capture:
`$SCRATCH/harbor-jobs/<run>/` (`model-calls/`). Another in-pod agent is one more `AGENT` value (`common.sh`
`agent_v_tag`, `agent_v_overlays`, `check_gym_agents`; its `run-<tag>.yaml`; `check.py`).

```bash
RUNS=ov bash experiments/chonk-sc/check.sh                    # step 0 (SMOKE=1 to check the smoke values)
SMOKE=1 AGENT=opencode DRY_RUN=1 bash experiments/chonk-sc/run-agent-v.sh   # setup + job script, no submission
SMOKE=1 AGENT=opencode bash experiments/chonk-sc/run-agent-v.sh   # 1 step, 4 x 8 = 32 (trainer data-parallel size 32)
AGENT=opencode bash experiments/chonk-sc/run-agent-v.sh           # 10 steps, 8 x 8, JOB_TIME 08:00:00
GATEWAY_PROXY=1 ...       # sandboxes and tunnel through the OpenSandbox server proxy (if the ingress gateway path fails)
REGISTRY_CHECK=pod ...    # before setup also start one test pod (default 1: manifest pull check only; 0: skip)
```

What to look at: `train step N/N`; `failure_<class>` per step (OpenCode writes no `agent_error_flags.json`, so only
`ok`, `infra`, `agent_timeout`, `verifier_timeout` and `other` can occur; a context overflow ends OpenCode and is
`ok` with the verifier's reward); masked and rejected rollouts (capture: unresolved parents, poisoned rows);
HTTP 400 context-length answers in `model-calls/`; OpenCode exit 124 (1740 s); reward per campaign.

## Long context: runs V and OV at 64K (`CTX=65536`)

Plan `research/reports/2026-11-20-long-context-agent-runs-plan.md` (workspace), user decisions 2026-11-20. Both
launchers take the same `CTX`-driven profile (`common.sh` `long_ctx_defaults` / `long_ctx_args`). Up to 24576 tokens
nothing changes; above it the defaults are:

| Knob | 24k (unchanged) | > 24576 (64K) | What it sets |
|---|---|---|---|
| `SFT_CKPT` | v0.1 iter_0019374 | v0.2 iter_0018315 | recipe (`recipes/apertus2-chonk-sftv02-alps-vllm-adamw-tools-20n.yaml`, 20 nodes), staged dir, `policy.model_name` |
| `THINKING` | medium (task file's frame) | high | `policy.generation.system_prompt_file=envs/apertus2-system-high.json`; no thinking budget |
| `CP` / `KCP` | 1 / 0 | CTX/8192 = 8 / 1 (CP > 4) | `context_parallel_size`, `make_sequence_length_divisible_by` 2 x CP, `linear_attention_cp_impl=kcp`; trainer DP 32/CP = 4 |
| `CAP` | none | 0.74 | `NRL_CUDA_MEMORY_FRACTION` (trainer) |
| `NCCL_MIN` | none | 60 (from 65536) | `NRL_NCCL_TIMEOUT_MINUTES` (NeMo-RL 0040) |
| `MAX_NEW` | 6144 | 16384 | `max_new_tokens` per turn (model_info, OpenCode's max_tokens follow) |
| `MAX_TURNS` | 30 | 100 | `harbor_agent_kwargs.max_turns` (OpenCode: steps) |
| `AGENT_CAP` | 1800 | 3000 | `harbor_agent_max_timeout`; OV: OpenCode `AGENT_CAP - 60` (2940), rollout/stall timeout `+4800` / `+5100` (7800/8100) |
| `TTL` | 3600 | 4800 | `harbor_environment_kwargs.sandbox_ttl_s` |
| `MASK_AGENT_TIMEOUT` | 0 | 1 | `harbor_mask_agent_timeout` (rule ii; on run V's Gym entrypoint NeMo-RL 0057 keeps masked rows out of the group baseline) |
| `MASK_OVERFLOW` | 0 | 1 | `harbor_mask_context_overflow` (rule i, Gym 0043); `check_gym_capture` requires Gym 0043 when 1 |
| `HANG_DUMP_AFTER_S` / `HANG_KILL_AFTER_S` | 900 / 2700 | 3600 / 14400 (from 65536) | hang watchdog (exported; reaching the job on Alps UNVERIFIED) |
| `STEPS` / `JOB_TIME` | 20 (V), 10 (OV) / 08:00:00 | 10 / 12:00:00; `SMOKE=1`: 1 step, 4 x 8, 03:00:00 | Daint's time limit for `normal`: UNVERIFIED |

Every knob can be set at any context (e.g. `THINKING=high` at 24k). At long context the job reads a copy of the recipe
(`$SCRATCH/chonk-sc/recipes/<run>.yaml`), and with `KCP=1` the launchers point setup and job at the KCP stack
(`kcp_setup`): pin copy with the `rl-kcp` commit and a container spec with fla 0.5.2 on `PYTHONPATH` in
`$SCRATCH/chonk-sc/kcp/`, and an EDF of their own (`nemo-rl-apertus2-kcp` for V, `nemo-rl-apertus2-sft-kcp` for OV).
The checkpoint export is linked whole when it carries `MODELING_SOURCE`, else its small files are copied (both
launchers, the same directory). The first run converts v0.2 to Megatron, and **that first conversion must not run
at CP 8**: NeMo-RL's `import_model_from_hf_name` does not apply `megatron_cfg.model_overrides`, so the conversion
builds the model without `linear_attention_cp_impl=kcp` and fails the a2a check `linear_num_key_heads // TP (28)
must be a multiple of CP (8)`. Convert once at CP 4 (`SMOKE=1 CTX=32768 NCCL_MIN=60 HANG_DUMP_AFTER_S=3600
HANG_KILL_AFTER_S=14400 bash experiments/chonk-sc/run-v-24k.sh`, ~30 min). The conversion directory
`$HF_HOME/nemo_rl/model_<model path with / as _>` depends only on the model path (not on CP, CTX or the overrides),
so every later run at CP 8 reuses it; the training model itself does get the overrides. Check it with
`ls "$SCRATCH/huggingface/nemo_rl/"*<checkpoint name>*` (`iter_0000000`, `latest_checkpointed_iteration.txt`).

```bash
CTX=65536 RUNS=ov bash experiments/chonk-sc/check.sh          # step 0 for both runs (SMOKE=1 for the smoke values)
SMOKE=1 CTX=32768 NCCL_MIN=60 HANG_DUMP_AFTER_S=3600 HANG_KILL_AFTER_S=14400 bash experiments/chonk-sc/run-v-24k.sh  # once: conversion at CP 4
SMOKE=1 CTX=65536 DRY_RUN=1 bash experiments/chonk-sc/run-v-24k.sh        # run V smoke: setup + job script only
SMOKE=1 CTX=65536 bash experiments/chonk-sc/run-v-24k.sh                  # run V smoke: 1 step, 4 x 8, 03:00:00
CTX=65536 bash experiments/chonk-sc/run-v-24k.sh                          # run V: 10 steps, 8 x 8, 12:00:00
SMOKE=1 CTX=65536 AGENT=opencode bash experiments/chonk-sc/run-agent-v.sh # run OV smoke
```

### KCP on Alps (`experiments/long-context/setup-kcp.sh`, once)

`setup-kcp.sh` clones the pinned Megatron into `$PROJECTS_DIR/megatron-lm-moe-apertus2-kcp`, checks out branch
`rl-kcp` at the pin's commit and applies `experiments/long-context/kcp/*.patch` (plain git, login node), then installs
flash-linear-attention 0.5.2 (`fla.ops.cp`) with `uv pip install --no-deps --target $PROJECTS_DIR/fla-0.5.2` for
python3.12 if present, else python3.14 (Alps login nodes have no python3.12). `$PROJECTS_DIR` comes from `sites/alps.env`
(`/users/$USER/projects`) unless `site.env` changes it; `/users` is mounted in the container.

```bash
cd ~/rl-infra && export PROJECTS_DIR="$(bash -c 'source sites/load.sh && rl_infra_load && echo "${PROJECTS_DIR}"')"; echo "${PROJECTS_DIR}"
command -v uv python3.14                                     # uv on the login node: UNVERIFIED
bash experiments/long-context/setup-kcp.sh
ls "${PROJECTS_DIR}/fla-0.5.2/fla/ops/cp" && git -C "${PROJECTS_DIR}/megatron-lm-moe-apertus2-kcp" log --oneline -2 rl-kcp
```

The container question: the job imports fla with the image's Python 3.12 from `PYTHONPATH`, while the wheels were
chosen for the login node's 3.14. With `--no-deps --target` only the wheel files of fla itself land in the directory,
so this is fine if flash-linear-attention 0.5.2 and fla-core 0.5.2 are pure-Python wheels (`py3-none-any`;
UNVERIFIED) and accept 3.14 in `Requires-Python` (UNVERIFIED). Check what was installed:

```bash
ls "${PROJECTS_DIR}"/fla-0.5.2/*.dist-info/ && grep -h '^Tag:' "${PROJECTS_DIR}"/fla-0.5.2/*.dist-info/WHEEL   # want py3-none-any
```

If the tag is not `py3-none-any`, or uv refuses 3.14 or is missing, delete `$PROJECTS_DIR/fla-0.5.2` and install for the
container's interpreter instead, either (a) from the login node, resolving for Python 3.12 on aarch64
(`uv pip install --python python3.14 --python-version 3.12 --python-platform aarch64-unknown-linux-gnu --no-deps
--target "${PROJECTS_DIR}/fla-0.5.2" flash-linear-attention==0.5.2 fla-core==0.5.2`; these uv flags with `--target`:
UNVERIFIED), or (b) inside the image on a compute node (pip in the image and internet from compute nodes: UNVERIFIED;
the EDF `nemo-rl-apertus2` exists after any earlier `setup.sh`):

```bash
srun -A "${ACCOUNT}" -p normal -N 1 -t 00:20:00 --environment=nemo-rl-apertus2 bash -c \
  "python3 -m pip install --no-deps --target ${PROJECTS_DIR}/fla-0.5.2 flash-linear-attention==0.5.2 fla-core==0.5.2"
```

Either way, an import check in the image costs one short allocation and catches a wrong install before a 20-node job:

```bash
srun -A "${ACCOUNT}" -p normal -N 1 -t 00:10:00 --environment=nemo-rl-apertus2 \
  python3 -c "import sys; sys.path.insert(0, '${PROJECTS_DIR}/fla-0.5.2'); import fla, fla.ops.cp; print(fla.__version__, fla.__file__)"
```

`CTX=65536 RUNS=ov bash experiments/chonk-sc/check.sh` then shows `ok` for the KCP Megatron and fla 0.5.2 (warnings
section), and the launchers stop before setup when either is missing.
