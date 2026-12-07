# Kimina Lean Server inside the training job

The verifier of the Lean tasks in `experts/lean/dev/kimina-goedel*.yaml`: Gym's `math_formal_lean` with the Kimina
verifier (Gym patch 0016) asks a [Kimina Lean Server](https://github.com/swiss-ai/kimina-lean-server) (swiss-ai's fork,
commit in `pin`) whether a proof compiles against Mathlib on Lean v4.34.0. The server runs on the training job's last
node (`KIMINA_NODE`: `last`, `first` or a node name), next to the trainer or vLLM there, with its REPLs confined by
bubblewrap (`repl-bwrap.sh`).

| File | Runs | Does |
|---|---|---|
| `run.sh` | login node | the repository's `run.sh` with `BATCH_SCRIPT=in_job.sbatch` and the endpoint overrides |
| `in_job.sbatch` | job, first node | starts `server_job.sh` (on the last node in a job step of its own, once the Ray head is up), restarts it when it dies (up to 3 times), runs `ray.sub` |
| `server_job.sh` | job, last node | stages Lean into `/dev/shm` (`stage_lean.py`), starts the server with the header of the rows (`dominant_header.py`), checks it (`check_server.py controls`), writes its address and key |
| `endpoint.sh` | job, driver start | waits for the server and prints its address or key into the training's overrides |
| `kimina.sh`, `env`, `pin` | sourced | server functions, defaults, the server and REPL commits |
| `setup.sh` | login node, once | installs the server, its Python venv and the Lean REPL into `KIMINA_INSTALL` |

## Set-up
1. `site.env`: `LEAN_TOOLCHAIN` (a Lean v4.34.0 toolchain) and `LEAN_PROJECT` (a Lake project with Mathlib compiled
   for it); on Alps the infra01 build `/capstor/store/cscs/swissai/infra01/lean_apertus_v2/lean-v4.34.0` with
   `LEAN_TOOLCHAIN=$LEAN_PROJECT/elan/toolchains/leanprover--lean4---v4.34.0`. `KIMINA_INSTALL` to use an existing install.
2. `bash experts/lean/scripts/kimina/setup.sh` (about a minute; safe to re-run).
3. Rows in `${RL_DATA_DIR}/lean-kimina/`: `goedel-clean.v434.jsonl` (37,953 Goedel RL V2 completion statements that
   elaborate on Lean v4.34.0, without near-duplicates of corrected miniF2F; built on branch `lean-kimina-fournode` with
   `backends/nemo-rl/lean-kimina/goedel_rows.py`) and `minif2f-corrected-x2.v434.jsonl` (`data/` here, gunzipped:
   corrected miniF2F valid 244 + test 242, each twice).

## Run
    bash experts/lean/scripts/kimina/run.sh                                       # 4 trainer + 2 vLLM nodes, async
    bash experts/lean/scripts/kimina/run.sh experts/lean/dev/kimina-goedel-sync.yaml   # 4 nodes, sync
    bash experts/lean/scripts/kimina/run.sh experts/lean/dev/kimina-goedel-64k.yaml    # 64K, async
    KIMINA_REPLS=32 bash experts/lean/scripts/kimina/run.sh experts/lean/dev/kimina-goedel-512x16.yaml  # 512 x 16
    # sync for any of them: SIZE=budget-sync (4 nodes, vLLM on the trainer GPUs)

The server needs about 2.2 GB per REPL at peak and 9 GB for the Lean copy in `/dev/shm`: 16 REPLs (the default,
`KIMINA_REPLS`) take about 44 GB. A REPL is replaced after 100 proofs (`KIMINA_MAX_REPL_USES`); reused without limit
they grow, and single proofs take a REPL to 16-24 GB. On the first node, next to the driver (48 GB at 512 x 16), the
Ray head (32 GB) and four trainer processes (41 GB each), host memory ran out at 512 x 16 (jobs 4094845, 4098648),
hence the last node; there run 4102194 kept at least 94 GiB free with 32 REPLs.
