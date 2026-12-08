# NeMo Gym training troubleshooting

This guide records failures observed while integrating a Gym resource server with the Apertus 2 NeMo-RL backend on Clariden. The driver log is written to `${OUT}/slurm/<job-id>-logs/ray-driver.log`; the Slurm launcher prints the complete path when a job is submitted.

## Missing data configuration

**Symptoms:** `ValidationError: data.max_input_seq_length Field required`, `data.shuffle Field required`, or `KeyError: 'num_workers'` during data-loader setup.

**Cause:** A task YAML used `data._override_: true`, replacing the complete inherited data block. The replacement omitted settings used by the trainer.

**Fix:** Include `max_input_seq_length`, `shuffle`, `num_workers`, and `use_multiple_dataloader` in the replacement block. For the Gym debug task these are `null`, `true`, `0`, and `false`, respectively. Check the trainer's data-loader requirements when adapting another backend.

## Preflight shows the wrong GRPO estimator settings

**Symptom:** The pre-submit summary shows the default estimator or leave-one-out setting even though the task YAML sets `grpo.adv_estimator`.

**Cause:** Older `preflight.sh` versions read the legacy top-level `grpo` fields instead of the nested estimator configuration.

**Fix:** Use a version of `backends/nemo-rl/preflight.sh` that reports `grpo.adv_estimator.name`, `normalize_rewards`, and `use_leave_one_out_baseline`. For exact IFGym VeRL parity, the expected estimator is `ifgym_per_turn_grpo` with leave-one-out disabled.

## Server package discovery fails

**Symptom:** `setuptools` reports `Multiple top-level packages discovered in a flat-layout` while building a resource server, and the Gym service exits during startup.

**Cause:** The pinned Gym runtime installs a server project in editable mode. Setuptools interpreted non-package directories such as `data/` and `configs/` as packages. `tool.uv.package = false` alone did not prevent that build.

**Fix:** For a server whose Python files are loaded from the Gym checkout rather than distributed as a package, explicitly disable setuptools module discovery in its `pyproject.toml`:

```toml
[tool.setuptools]
py-modules = []
```

Use an explicit package list instead when the server needs to distribute Python modules. Verify the project builds, then rerun the Gym startup test. IFGym applies the empty-module setting to both its server and agent projects.

## IFGym GRPO patch raises `IndentationError`

**Symptom:** NeMo-RL fails to import `ifgym_grpo_adapter.py` after the custom patch is applied.

**Cause:** The new-file hunk in `0035-IFGym-per-turn-GRPO.patch` declared fewer lines than it contained, so the adapter was truncated during patch application.

**Fix:** Keep the hunk count at 148 lines and prepare a fresh dedicated NeMo-RL checkout with `prepare_checkout.sh`. Run the CPU IFGym patch tests before submitting a trainer job.

## IFGym has two different step limits

`resources_servers/ifgym/configs/ifgym.yaml` sets the maximum assistant turns in one Gym episode. `grpo.max_num_steps` sets optimizer updates. NeMo Gym manages the turns inside a single rollout; its NeMo-RL `grpo.max_rollout_turns` must remain `1`.

## IFGym turn rewards do not match generated turns

**Symptom:** The estimator raises `IFGym generated turns and rewards do not match in rollout ...` after a conversation reaches the model context limit. Job `3884555` showed a long second response followed by an empty third response and an extra checker reward.

**Cause:** The pinned Gym model server can represent context overflow as an incomplete empty response with no generated tokens. Scoring that placeholder creates a reward for a turn with no trainable token span.

**Handling:** The IFGym server drops a no-token overflow response and every later turn, preserves completed-turn rewards, and records `info.truncation_reason: context_exhausted`. It also drops the attempted turn when its reported prompt-plus-completion usage reaches the configured sequence limit. The launch script reads `policy.max_total_sequence_length` from the selected recipe and passes it to the Gym server. The server uses that value instead of a separate hardcoded cutoff. If no turn generated tokens, the agent flags the rollout for NeMo-RL's zero-loss masking path. Genuine generated empty answers are still checked. The recipes cap each response at 2,048 tokens. `train/ifgym_agent/context_exhausted/mean` is the W&B fraction of training rollouts with this reason. The generic NeMo Gym `train/truncation_rate` uses an exact recorded-length comparison and can miss this case.

Focused CPU tests cover the Gym boundary and agent flag with framework boundaries stubbed. A full model rollout and training step are still needed to validate the integrated behavior. Old rollout files predate the reason field and cannot establish this rate retrospectively. Launch setup stages workspace Gym files before job submission; avoid staging into a checkout used by a running job.

## Sequence length and packing budgets

`policy.max_total_sequence_length` sets the model and Gym turn limit. The IFGym recipes currently set it to 32,768. The launch script reads the selected recipe value and exports it for the Gym server. The workflow passes the same value to continuation jobs. Do not add another numeric limit in `app.py` when changing a recipe.

If a turn's prompt or completion reaches the configured limit, IFGym drops that whole attempted turn and all later turns. Earlier completed turns and their rewards remain. The server also recognizes an explicit context-window overflow response. A first-turn overflow has no usable turn and follows the existing zero-loss masking path rather than failing training.

The packing budgets are separate settings. `train_mb_tokens` and `logprob_mb_tokens` limit tokens per packed microbatch only when sequence packing is enabled. The Apertus IFGym recipe disables packing and sets `policy.dtensor_cfg.automodel_kwargs.attn_implementation: sdpa`. This avoids the packed variable-length backward path implicated in the Apertus failure. The Chonk IFGym recipes enable packing and set both budgets to 32,768, matching `policy.max_total_sequence_length`. They use Megatron's existing attention backend. The Apertus failure has not been shown to reproduce on Megatron, and Chonk has not had an IFGym GPU run. Do not apply the DTensor Automodel SDPA option to Chonk.

The other Chonk Megatron experiment configs were audited separately. Launchable Megatron recipes generally enable packing. The intermediate `chonk-gsm8k-9n-megatron-vllm-ep4.yaml` inherits packing disabled from its DTensor base, while its `chonk-gsm8k-9n-megatron-128x16.yaml` Megatron descendant enables it. IFGym's packing settings do not change the other Chonk experiments.

## Historical CUDA illegal memory access

**Symptom:** Apertus 8B debug job `3884921` collected its 2,048 training rollouts and computed log probabilities, then failed at `Training policy` with a CUDA illegal memory access reported by the distributed watchdog. The traceback notes that CUDA errors are asynchronous, so the watchdog frame does not identify the original failing kernel.

**Status:** The cause of that run is not established. Its worker traceback was in activation-checkpoint recomputation through Apertus attention and FlashAttention, but asynchronous error reporting does not identify the failing operation. The run used sequence packing and a 16,384-token total limit. Those are diagnostic details, not established causes. The no-packing SDPA workaround is specific to Apertus. Chonk IFGym now enables packing with 32,768-token budgets to match its sequence limit, but no Chonk GPU run has established whether the Apertus failure reproduces on Megatron. Do not treat the Apertus workaround as proof that every CUDA illegal memory access is fixed.

Historical run note, 2026-11-14: job `3940049` completed all five debug steps, saved `checkpoints/single/step_5`, and exited with code 0. At that time, the Gym server still had a 16,384-token cutoff, so the run verified the no-packing Apertus SDPA path but did not verify 32k turn handling. The current config-derived cutoff applies to newly staged launches. A running job's prepared Gym checkout does not update when the workspace changes; prepare a fresh checkout for a new code version.

Failure notes, 2026-11-14: Apertus 8B job `3937111` failed during its first optimizer step with an illegal memory access reported in FlashAttention's `flash_attn_gpu.varlen_bwd()`, at a 32k maximum sequence length. In a later reported debug traceback, the error surfaced while `torch.random.fork_rng` restored CUDA RNG state. Because CUDA errors can be reported asynchronously, that `fork_rng` frame may reflect an earlier kernel fault; it does not establish that RNG restoration caused the failure. These failures are separate from successful job `3940049`, which completed five steps with packing disabled and SDPA but still had the old 16k Gym cutoff. Chonk IFGym now uses Megatron with packing enabled and 32k budgets, but has not been GPU-tested.

Do not retokenize training trajectories as a presumed fix. The training path uses the token IDs and log probabilities returned during generation, and re-tokenized text need not reproduce those exact spans. Human-readable rollout dumps are for inspection and do not retain the original token arrays.

## NeMo Gym rejects `grpo.max_val_samples`

**Symptom:** Startup fails with `A non-null grpo.max_val_samples parameter is not supported` after loading the train and validation files.

**Cause:** The NeMo Gym entrypoint validates the entire supplied validation dataset and rejects truncating it through `max_val_samples`.

**Fix:** Sample the desired validation rows into the JSONL file itself, and set both `grpo.max_val_samples` and `grpo.val_batch_size` to `null`. NeMo Gym sets them from the loaded validation dataset length.

## vLLM chat endpoint has no tokenizer

**Symptom:** Gym rollouts fail with HTTP 500 and the vLLM chat endpoint raises `AssertionError: tokenizer is not None`.

**Cause:** The generation configuration set `policy.generation.vllm_cfg.skip_tokenizer_init` to `true`. The chat endpoint needs a tokenizer to render conversation messages.

**Fix:** Set `policy.generation.vllm_cfg.skip_tokenizer_init: false` in the Gym training recipe and restart the job. This failure occurs before reward calculation.

## Conda settings do not affect the training container

**Symptom:** A module is installed in a login-node Conda environment but a Gym server cannot import it during a Slurm run.

**Cause:** The training driver runs in the container and Gym creates separate service environments. These are distinct from the login-node Conda environment.

**Fix:** Declare server dependencies in that server's project metadata and ensure any local package source path resolves inside the pinned Gym checkout. Container-level overlay dependencies are managed by `backends/nemo-rl/apertus2/pydeps.sh`.

## Startup warnings

`Container fingerprint file not found, skipping version check` means the automatic image/source compatibility check was not performed. It is not evidence that the versions are compatible; verify the pinned stack with a real startup and training test.

`pynvml` and PyTorch `register_constant` deprecation messages are warnings. Do not upgrade packages solely because of these messages in a pinned container; check whether startup and training complete first.

W&B may report `Artifact type 'code' is reserved for internal use` while initializing code logging. The observed runs still initialized W&B and uploaded their Git-diff artifacts. Verify the intended artifacts and metrics in the run rather than treating that message as proof that all code artifacts were saved.

On the 2026-11-07 one-node IFGym debug run, vLLM also logged failed optional imports for `triton_kernels.matmul_ogs` and `nixl_ep_cu13`. All four vLLM workers and the Gym services still initialized, and training reached optimizer updates. Treat these as non-fatal only when the worker and service startup completes; investigate before enabling features that require those packages.

The same run logged `Could not apply MessageQueue bind-retry patch: expected snippet not found`. It did not block this one-node run. The warning identifies a possible `EADDRINUSE` failure for engines spanning multiple nodes; verify the patch against the exact pinned vLLM source before multi-node use. Do not suppress the warning without that check.

## W&B destination

`WANDB_PROJECT` identifies the project and `WANDB_ENTITY` identifies its owning user or team. The launcher reads a key from `WANDB_API_KEY`, or from `WANDB_KEY_FILE` (default `~/.wandb_api_key`). Do not print the key while diagnosing authentication. Check the project and run URL printed by W&B in the driver log. Full Gym result tables contain prompt and response text.

## W&B returns HTTP 401 in a Slurm job

**Symptom:** The trainer fails during W&B initialization with `CommError`; W&B logs show HTTP 401 from `api.wandb.ai/graphql` before any optimizer step.

**Cause:** If `WANDB_PROJECT` is unset, the NeMo-RL launcher does not pass the configured key file into the container. W&B may then fall back to an old `~/.netrc` credential, while the resolved config uses the default `grpo-dev` project.

**Fix:** Set `WANDB_PROJECT`, `WANDB_ENTITY`, and `WANDB_KEY_FILE` before launching. The launcher should use the intended project/team and a readable key file, for example `if-gym`, `nutemmax-epfl`, and `~/.wandb_api_key`. Never put the key itself in command-line overrides or logs.

## Slurm rejects a submission with `QOSMaxSubmitJobPerUserLimit`

**Symptom:** `sbatch` rejects a new run with `Job violates accounting/QOS policy (job submit limit, user's size and/or time limits)`.

**Cause:** The account has reached its current Slurm submission quota. This is independent of the Gym configuration and model startup.

**Fix:** Leave already submitted jobs untouched and submit remaining runs as quota slots become available. Omit `DEPENDENCY` when independent jobs are allowed to schedule concurrently; add a dependency only when ordering is required.
