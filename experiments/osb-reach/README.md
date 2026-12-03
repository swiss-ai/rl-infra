# OpenSandbox checks before and after a run

Registry and capacity checks for the OpenSandbox pods of the Harbor runs. `registry_precheck.sh` runs in
`../chonk-sc/run-v.sh` and `run-agent-v.sh` before setup; `registry-diag.sh` and `pending.py` diagnose pods that stay
Pending; `registry_check.sh` checks one image alone.

Network facts the per-sandbox model tunnel (`../harbor-capture-sc/tunnel-sc.yaml`) is built on, measured with this
directory's earlier probes: a pod cannot open a TCP connection to a compute node (jobs 5238624, 5238974, 5244154:
silent drop); the node reaches every pod through the OpenSandbox server proxy, HTTP and WebSocket (job 5244154); a
chisel reverse tunnel over that WebSocket carries the pod's `127.0.0.1:8000` to the node.

## Why do pods stay Pending? (`pending.py`, no kubectl needed)

Job 5317993 (SWE-Lego): all 512 creates ended in `HTTP 504 KUBERNETES::POD_READY_TIMEOUT`, Pending after
600 s; the server deletes the sandbox when its ready wait fails. `pending.py` reads the state while it waits,
with the tenant API key only: one sandbox per case, `GET /v1/sandboxes/{id}` (state, reason, message) and the
Kubernetes events (`GET /v1/sandboxes/{id}/diagnostics/events`) every 5 s, then delete. Standard library only;
runs on the login node (or any node that reaches the API), at most WAIT_S (900 s) + a few seconds.

    cd ~/rl-infra && python3 experiments/osb-reach/pending.py      # task.toml default: $SCRATCH/osb/swe_lego_v05/tasks/adamchainz__time-machine-298

Every case sends registry credentials unless it says noauth: RL_REGISTRY_USERNAME/PASSWORD if set, else the
`name:password` line of RL_REGISTRY_CRED_FILE (~/.rl_registry_cred), else the old anonymous/unused placeholder.
The image and the swe-full resources come from the task.toml's `[environment]` table (the agent pod; verified
tasks also have a `[verifier.environment]`). Exit 0 when every case reached Running.

## Registry or capacity? (`registry-diag.sh`, before rerunning a run whose pods stayed Pending)

Job 5374114 (run OV smoke): all 64 creates Pending for 600 s, on 4 rl-registry images. One command on the login
node (~15 min) runs `registry_check.sh` on a verified task's agent and verifier image, then `pending.py --cases
small,swe-small,swe-full` on it; the header says how to read the result. Log: `$SCRATCH/osb-reach/registry-diag-<date>.log`.

    cd ~/rl-infra && bash experiments/osb-reach/registry-diag.sh [task-regex]     # default: sdmetrics

`registry_check.sh` exits 0 when the robot account may pull the image (1 otherwise). `registry_precheck.sh
<train.jsonl> <harbor_data_dir>` checks the first task's images with it; run-v.sh and run-agent-v.sh call it before
setup and refuse to submit when it fails (REGISTRY_CHECK=0 skips it, =pod also starts one test pod).

| Case | Image | Resources | |
|---|---|---|---|
| `small` | `python:3.12-slim` | 1 CPU, 1024 MiB, 2 GiB | as the micro tasks (they run) |
| `swe-small` | the task's SWE-Lego image | 1 CPU, 1024 MiB, 2 GiB | does the image start? |
| `swe-full` | the task's SWE-Lego image | 4 CPU, 4096 MiB, 10 GiB | exactly job 5317993's pods |
| `swe-req` | the task's SWE-Lego image | limits as swe-full, requests 0.5 CPU / 512 MiB | Gym's upstream `harbor_agent_opensandbox_training.yaml` requests, which our `envs/harbor-osb-sft.yaml` (`_override_`) drops |
| `swe-full-noauth` | the task's SWE-Lego image | as swe-full, no `image_auth` | do the placeholder credentials hurt? |

`swe-small` Running and `swe-full` Pending: scheduling or quota (the events say `FailedScheduling` /
`Insufficient ...`); `swe-req` Running means the fix is the requests. Both Pending: the image (events
`Pulling` / `ErrImagePull` / `ImagePullBackOff`); `swe-full-noauth` Running means the credentials.
`small` Pending too: the tenant or the cluster. `--cases` picks cases, `--task-toml` another task.
