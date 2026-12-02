# Token capture at the model endpoint and the per-sandbox model tunnel (Single-Controller)

Two task overlays that run OV (`../chonk-sc/run-agent-v.sh AGENT=opencode`, `common.sh` `agent_v_overlays`) merges
after the verified task file: `opencode-sc.yaml` puts OpenCode inside each OpenSandbox pod instead of Terminus-2, and
`tunnel-sc.yaml` gives each pod a reverse tunnel to the model (pod `127.0.0.1:8000` -> `policy_model`). The token ids
are recorded at the model endpoint (Gym's token capture), not by a per-agent wrapper. Run OV's own values (OpenCode
working directory and time limit, context, agent cap) come from `../chonk-sc/run-ov.yaml` and the launcher.

| File | What |
|---|---|
| `opencode-sc.yaml` | overlay: OpenCode (pinned binary in the pod) instead of Terminus-2, model via the tunnel, `sampling_overrides` |
| `tunnel-sc.yaml` | overlay: per-sandbox reverse tunnel, sandbox `127.0.0.1:8000` -> `policy_model` |
| `../../backends/nemo-rl/apertus2/patches/gym/0011-0013` | Kostas Pitas (from `main`'s Harbor 0.25.0 port): Harbor 0.25.0 (separate verifier environments), its job options and exec user, `image_auth_file`. 0014-0031 are ported onto them (`research/reports/2026-11-11-gym-patches-on-harbor-0.25.md` in the workspace, not in this repo) |
| `../../backends/nemo-rl/apertus2/patches/gym/0014-*.patch` | `harbor_agent` builds the agent's model URL with `base_url_for_run` (rollout capture prefix); new `harbor_model_base_url` |
| `../../backends/nemo-rl/apertus2/patches/gym/0015-*.patch` | `OpenCodeNemoGym` agent; no masking of empty-output rollouts under capture |
| `../../backends/nemo-rl/apertus2/patches/gym/0016-*.patch` | `harbor_environment_kwargs.model_tunnel`: chisel tunnel per sandbox, opened in `NemoGymSandboxEnvironment.start()` |
| `../../backends/nemo-rl/apertus2/patches/gym/0017-*.patch` | tunnel fix after job 5245999: server start waits for `Listening on`; pod-side log in errors |
| `../../backends/nemo-rl/apertus2/patches/gym/0018-*.patch` | `MiniSweAgentNemoGym` agent: per-run `api_base`, rollout sampling params, no litellm cost lookup, `max_turns` call limit |
| `../../backends/nemo-rl/apertus2/patches/gym/0019-*.patch` | fix after job 5253837: mini-swe-agent sends messages with `role`/`content` only (its `extra` field got 422 on every second call) |
| `../../backends/nemo-rl/apertus2/patches/gym/0020-*.patch` | fix after job 5255374: the `max_turns` call limit raises `CallLimitReached` (mini's `LimitsExceeded` made `mini` prompt on stdin -> `EOFError`) |
| `../../backends/nemo-rl/apertus2/patches/gym/0021-*.patch` | fix after job 5256202 (Gym token capture, upstream code): an assistant reply with no text and no tool call added nothing to the lineage fingerprint, so the next call matched two ledger rows and its rollout was rejected `unresolved_parent` (62/192 rollouts with Chonk). Empty turns now hash a marker; `FINGERPRINT_VERSION` 2. Report `research/reports/2026-11-04-capture-unresolved-parent-fix.md` (alpernates workspace). |
| `../../backends/nemo-rl/apertus2/patches/gym/0022-*.patch` | fix after job 5302914 (Gym token capture, upstream code): with a reasoning parser the model server folds the reply's reasoning into its text as `<think>...</think>` before capture fingerprints it; an agent that echoes only the visible text (Terminus-2, `interleaved_thinking: false`) matched no ledger row and the rollout was rejected `unresolved_parent` (173/192 rollouts on the SFT checkpoint). Leading think blocks of model-authored text are now stripped before hashing, so both echoes resolve; `FINGERPRINT_VERSION` 3. nemo-gym branch `capture-think-fix` 9f385f3f2. Report `research/reports/2026-11-09-job-5302914-run-s-sft.md` (alpernates workspace). |
| `../../backends/nemo-rl/apertus2/patches/gym/0023-*.patch` | upstream Gym `295e2e681` (#3301), backport: the capture ledger records the response actually served to the client (needed by 0024). |
| `../../backends/nemo-rl/apertus2/patches/gym/0024-*.patch` | upstream Gym `1c2dcc773` (#3382), backport, for agents that always stream (OpenCode): under worker-owned capture (`external_staging`) a `stream: true` request got 422 (`base_responses_api_model.py`); now the engine call is made non-streaming, committed to the ledger, and replayed to the client as SSE (`chat_streaming.py` / `responses_streaming.py`). No byte reaches the client before generation ends. Conflict: `FINGERPRINT_VERSION` 4 (ours was 3). nemo-gym branch `capture-stream-replay`. Design note `research/research_notes/2026-11-10-gym-stream-replay-design.md` (alpernates workspace). |
| `../../backends/nemo-rl/apertus2/patches/gym/0025-*.patch` | test only: the `_Ledger` helper of the 0021/0022 tests stamps `fingerprint_version`, which parent resolution requires since 0024. |
| `../../backends/nemo-rl/apertus2/patches/gym/0026-*.patch` | `OpenCodeNemoGym` for in-pod GRPO, OpenCode pinned 1.17.11 (keys checked against its source): run command `opencode ... run --format=json --title 'NeMo Gym' -- <instr> 2>&1 </dev/null \| tee` (stdin: `opencode run` reads a non-TTY stdin to EOF first, cli/cmd/run.ts:399 = the silent job 5236016), optional `timeout` wrapper (`opencode_timeout_sec`), `opencode_debug`; config: only provider `nemogym`, provider `timeout`/`headerTimeout` false (stream replay sends nothing until generation ends; a retry is an extra captured call), model `limit` from `model_info`, title/compaction/prune/snapshot off, `agent.build.steps` = `max_turns`, `task`/`webfetch`/`websearch`/`todowrite` denied, `opencode_config` deep-merged last; install: standalone binary from GitHub releases with built-in sha256 (`opencode_install: binary`, default) or npm. nemo-gym branch `opencode-adapter`. Note `research/research_notes/2026-11-10-opencode-adapter-patch.md` (alpernates workspace). |
| `../../backends/nemo-rl/apertus2/patches/gym/0027-*.patch` | opt-in `harbor_mask_agent_timeout` (default false = unchanged): mask rollouts whose agent hit Harbor's agent timeout. |
| `../../backends/nemo-rl/apertus2/patches/gym/0028-*.patch` | fix to 0026: `pipefail` only where the pod's shell supports it (a `set -o pipefail` error would end `/bin/sh` before OpenCode starts). |
| `../../backends/nemo-rl/apertus2/patches/gym/0029-*.patch` | after job 5314432: `opencode_workdir` (absolute path, default unset): the command runs `mkdir -p <dir> && cd <dir>` first, so OpenCode's project is the task directory, not `/` (OpenCode warned `failed to initialize fff`). `opencode-sc.yaml` sets `/app`. |
| `../../backends/nemo-rl/apertus2/patches/gym/0030-*.patch` | fix after job 5316800 (token capture): a tool call with unparseable arguments (OpenCode echoes it as `invalid`) keeps the lineage |
| `../../backends/nemo-rl/apertus2/patches/gym/0031-*.patch` | `sandbox_provider_options.image_auth_registry`: the credentials of `image_auth` / `image_auth_file` (0013) go only to images from that registry host, not to Docker Hub |
| `../../backends/nemo-rl/apertus2/patches/gym/0032-*.patch` | fix after job 5329860 (Harbor 0.25): `Job.create` validates the agent kwargs (`preflight`) before any trial; the OpenCode and mini-swe-agent adapters now hand it only what their `__init__` passes on, otherwise every kwarg is an "Unknown option" and every rollout is empty |
| `../../backends/nemo-rl/apertus2/patches/gym/0033-*.patch` | fix after job 5330618 (Harbor 0.25): the OpenCode and mini adapters drop the Terminus-2 kwargs of Gym's `harbor_agent_opensandbox_training.yaml` (`enable_summarize`, `collect_rollout_details`, `trajectory_config`, `nemo_model_server_timeout_sec`), which an agent overlay cannot delete and Harbor 0.25 rejects |
| `../../backends/nemo-rl/apertus2/patches/gym/0034-*.patch` | a failed Harbor job is reported on stderr at once, with its exception type (it went to buffered stdout and was lost, jobs 5329860/5330618) |
| `../../backends/nemo-rl/apertus2/patches/gym/0035-*.patch` | fix after jobs 5350472/5355345: Terminus-2 re-asks without limit after a reply that hit `max_tokens` with nothing salvageable (320x, then a recursion error, no reward); `Terminus2NemoGym` ends the episode after `max_consecutive_truncations` (default 8, `None` = no limit) such replies in a row, and the verifier still runs. OpenCode/mini drop the kwarg (`SHARED_AGENT_KWARGS`) |
| `../../backends/nemo-rl/apertus2/patches/gym/0036-*.patch` | fix after job 5356101: after a reply that hit `max_tokens` with nothing salvageable, Terminus-2 appended it plus "ERROR!! NONE of the actions ..." and re-asked; with the token ids attached to the last answered reply the endpoint dropped the observation of the commands that did run (619 turns in 412 of 1302 trials). `Terminus2NemoGym` takes the two messages back and asks again with the same prompt (a fresh sample); `truncation_retry: harbor` (default `resample`) restores Terminus-2's re-ask. OpenCode/mini drop the kwarg |
| `../../backends/nemo-rl/apertus2/patches/gym/0037-*.patch` | after jobs 5356101/5358015/5359900: every rollout gets a failure class (`ok`, `context_overflow`, `model_truncation_loop`, `agent_timeout`, `verifier_timeout`, `infra`, `other`): `failure_class`/`failure_detail` in the `/run` response and one 0/1 field per class, logged by NeMo-RL as `train/harbor_agent/failure_<class>/mean`; an OpenSandbox command-status timeout that Harbor reports as `VerifierTimeoutError`, and a sandbox that died during the episode (Terminus-2 catches it, the verifier runs), count as `infra`. A reply cut by the context ceiling (fewer tokens than the output limit, or prompt + reply at `model_info.max_input_tokens`) ends the episode as a context overflow instead of 8 resamples into the same wall (`context_limit_truncation: overflow`, default; `resample` = old path). The SDK's ERROR + traceback for a 404 on `/logs/artifacts` is one DEBUG line. OpenCode/mini drop the kwarg |
| `../../backends/nemo-rl/apertus2/patches/gym/0038-*.patch` | Kostas (main's 0014): a trial on a local dataset names its task directly (JobConfig.tasks) instead of a DatasetConfig that reads every task.toml of the directory once per trial (211 s per trial on 10,810 tasks) |
| `../../backends/nemo-rl/apertus2/patches/gym/0039-*.patch` | Kostas (main's 0015): `harbor_environment_build_timeout_multiplier` for the environment start timeout alone (a pod's wait in the cluster queue counts against it; some tasks allow 120 s) |
| `../../backends/nemo-rl/apertus2/patches/gym/0040-*.patch` | after job 5365870 (rl-registry outage): `create.deadline_s` for the OpenSandbox provider (default null = unchanged): no new create attempt starts once that many seconds have passed since the first one (the attempt in flight finishes; the last error is raised as when the retries run out, still class `infra`). With the server's 600 s pod-ready limit and `retries: 10` one create could hang ~6900 s and stall a step (step 3: 6554 s waiting); `envs/harbor-verified-sft.yaml` sets 1200 (at most 2 attempts) |
| `../../backends/nemo-rl/apertus2/patches/gym/0041-*.patch` | after job 5365870: `harbor_mask_infra` (default true) masks every `infra` rollout, also without token capture; before, without capture only rollouts with no output were masked, so 45 trials whose verifier pod never started after a full episode would have trained as reward 0 |
| `../../backends/nemo-rl/apertus2/patches/gym/0042-*.patch` | after job 5365870: a `length` reply counts as cut by the context only if prompt + completion is within max(256, 1%) tokens of `max_input_tokens` (0037 also counted every reply shorter than the output limit: 73 cuts, at least 22 with room left; the Apertus 2 endpoint reports `length` for an output without a reply frame); other `length` replies are resampled as before. Errors carry prompt/completion/limit numbers; "prompt does not fit" only when the server rejected the first prompt |
| `../../backends/nemo-rl/apertus2/fetch-chisel.sh` | chisel 1.12.0 (amd64 + arm64, pinned sha256) into `CHISEL_DIR` |

How the tokens travel: NeMo-RL turns Gym's `token_id_capture` on for all agents and switches the
token echo off. `harbor_agent` gives the Harbor agent
`<model server>/ng-rollout/<rollout id>/training-token-capture/v1` as its model URL, so every model
call of a rollout is recorded under that rollout id (ledger under
`$SCRATCH/nemo-rl/logs/<RUN>/exp_001/gym_token_capture/`). The trainer rebuilds the training rows
from that ledger (`RolloutReassembler`); the agent's own output carries no token ids.

## Gym with the patches

`setup-gym.sh` puts every patch in `patches/gym/` on the pin's
working tree: 0001-0005 (rubric judge, code-gen, from `main`), 0006-0009 (Kostas Pitas'
OpenSandbox commits from `swissai/harbor_agent_osb_v0.7.0`, as rebuilt on the pin; main's
export), 0010 (from `main`: OpenSandbox `connection.api_key_file`), 0011-0013 (Kostas Pitas: Harbor
0.25.0, its job options, `image_auth_file`), 0014-0022 (ours), 0023-0024 (upstream Gym backports:
streaming under worker-owned capture), 0025-0034 (ours, ported to Harbor 0.25.0). One
checkout serves every run; 0014 and 0015 are no-ops without `token_capture` (the URL
is unchanged, masking as before), 0016 without `model_tunnel`. Re-running re-applies them when
the patch set changed.

    cd ~/rl-infra
    bash backends/nemo-rl/apertus2/setup-gym.sh

## The tunnel (`tunnel-sc.yaml`)

After creating the sandbox, `NemoGymSandboxEnvironment` (Gym patches 0016/0017) starts `chisel server --reverse` in the
pod (the binary Breithorn mounts into every sandbox, Gym 0047) and `chisel client` in the Harbor Ray task on the node
(through the OpenSandbox proxy, `provider.endpoint(8765)`; the node's arm64 client comes from `fetch-chisel.sh`), then
GETs `policy_model`'s `/health` from inside the pod through `127.0.0.1:8000`. A failure there fails the trial in
environment setup (infra failure, retried up to `max_infra_attempts_per_prompt`). Each trial's `trial.log` has one
`model_tunnel ... up in <s>` line.

Tunnel shortcuts still open: `tls_skip_verify: true`; the OpenSandbox API key and the sandbox's
secure-access token are in the chisel client's argv on the node (chisel takes headers only as
flags; its own per-sandbox password goes through `AUTH`).

## OpenCode in the pod (`opencode-sc.yaml`)

OpenCode runs in the pod and calls `http://127.0.0.1:8000/ng-rollout/<id>/training-token-capture/v1` through the
per-sandbox tunnel. Needs Gym patches 0023-0029 and 0047 (`common.sh` `check_gym_capture` / `check_gym_agents` check
their markers):

- OpenCode (AI SDK) always streams. With 0023/0024 (upstream backport) the model server makes the
  engine call non-streaming, commits the tokens and replays the reply as SSE; nothing reaches the
  pod before generation ends, so OpenCode's provider timeouts are off (0026).
- Install: the binary Breithorn mounts read-only into every sandbox (`opencode_install: mounted`,
  `/opt/rl-tools/opencode/<version>/opencode`, Gym 0047); setup checks that it is there and logs its `--version`.
  Downloading it in the pod (`binary`, 0026/0044) and uploading it from the node (`upload`, 0045) remain for other
  clusters.
- Extra conversations mask the rollout under capture (more than one root/chain). 0026 switches off
  the title call, compaction/pruning and sub-agents (`task`), and denies `webfetch`/`websearch`/`todowrite`.
- Sampling: OpenCode sends no temperature (a model it does not know has the temperature capability
  off), and top_p 1 only for "qwen" model ids, so the request does not carry the train profile that
  NeMo-RL's HTTP server asserts; `opencode-sc.yaml` sets `sampling_overrides` with the train values.
- `opencode run` reads a non-TTY stdin to EOF before starting (the silent job 5236016); the command
  closes it (`</dev/null`). `OPENCODE_TIMEOUT_SEC` ends OpenCode before Harbor's agent timeout (`opencode-sc.yaml`:
  870 s for the 900 s micro tasks; run OV, `run-ov.yaml`: 1740 s, `AGENT_CAP` - 60 at long context), so
  `command-0/return-code.txt` (124 on timeout) and `agent/opencode.txt` are written.
- Working directory (`opencode_workdir`, 0029): `opencode-sc.yaml` sets `/app`; run OV unsets it, so OpenCode runs in
  the task image's WORKDIR (`run-ov.yaml`).

Check per trial: `agent/opencode.txt` (JSON events, no 422, no stream/timeout errors),
`agent/opencode-data/opencode/log/`, `command-0/return-code.txt` (0 or 124). Per rollout in the capture metrics:
roots 1, chains 1, unresolved_* 0. OpenCode writes no ATIF trajectory at this Harbor pin, so the ledger (and run
OV's model-call capture) is the only record of the model calls. OpenCode retries 5xx responses; each retry is an
extra captured call.
