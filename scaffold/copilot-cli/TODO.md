# TODO / open questions — scaffold-only, NOTHING DONE

**Scope:** scaffolding + tests only. NOT used; NOT run; NOT trained on; NOT added to any
launcher; NOT applied; NOT a legal opinion; NOT claiming license cleanliness; NOT claiming it
works. GitHub Copilot CLI proprietary, not modified/vendored, notices retained, no trademarks.

## TODO (not done)

- [ ] Implement `CopilotCliNemoGym.install` (currently stub raising). Official, **unmodified**
      Copilot CLI install only: `curl -fsSL https://gh.io/copilot-install | bash` OR image
      `ghcr.io/github/copilot-cli` + `COPILOT_CONNECTION_TOKEN`; retain notices; no trademarks;
      no vendoring; no `/tmp`. **Not downloading Copilot CLI here.**
- [ ] Implement `CopilotCliNemoGym.run` (currently stub raising) mirroring `installed_compat`
      (`run_commands`, `PIPEFAIL_IF_SUPPORTED`, `timeout -k`, instruction handling, `</dev/null`,
      no-raise on non-zero, logs, `populate_context_post_run`). Copilot CLI real flags
      (`-p`, `--yolo`, `--output-format json`, ...) NOT asserted (not inspected as a built
      binary; not run). Keep `check_model_credentials` no-op only if pure-BYOK needs no GitHub
      auth (UNVERIFIED).
- [ ] Finish `copilot_pod/install-copilot-cli.sh.j2` (currently stub `exit 1`); `bash -n` both
      raw + rendered; do not run.
- [ ] Wire `harbor_agent_import_path`
      (`...custom_agents.copilot_cli_nemo_gym:CopilotCliNemoGym`), overlay, `run-agent-v.sh`/
      `common.sh`/`check.sh`/`check.py`, masking keys, fetch-* — **NOT now** (scaffold-only; no
      launcher; no run). Confirm name (`copilot-cli-nemo-gym`? `CopilotCliNemoGym`? `copilot`?
      `copilot-cli`?) + agent name + `harbor_agent_name: null`.
- [ ] Re-export real `git format-patch` to `backends/nemo-rl/apertus2/patches/gym/0054-...`
      (`setup-gym.sh` re-applies on stamp change; `check_gym_agents` new case) — **NOT now**
      (not applied; scaffold patch kept OUT of `patches/gym/*`).
- [ ] Run `pytest`, `bash -n`, `py_compile`, `git diff --stat`. **Do NOT** run Copilot CLI,
      cluster smoke, RL, or training. **No outputs for training.**

## Open questions (honest; unresolved)

1. **BYOK + Copilot subscription.** Does `copilot` require an active Copilot subscription +
   `Copilot Requests` + GitHub auth (`/login` / `GH_TOKEN` / `GITHUB_TOKEN` /
   `COPILOT_CONNECTION_TOKEN`) **even in pure-BYOK mode** (`COPILOT_PROVIDER_BASE_URL` +
   own model + no `COPILOT_PROVIDER_API_KEY`)? Verified facts say BYOK activated by base-url;
   `COPILOT_PROVIDER_API_KEY` omit if no auth; NOT `providers.json` alone; `--model` w/o
   base-url silently substitutes subscription model (#5343); README says subscription
   prerequisite. **UNVERIFIED.** Service terms are separate + plan-specific; in BYOK-to-my-
   model, are GitHub outputs relevant? (probably not, but not verified); `Copilot retains
   prompts`. **NOT A LEGAL OPINION.**
2. **Which repo.** Custom-agent code lives in **Gym** (`nemo-gym/...custom_agents`); re-export
   patch into rl-infra `patches/gym/00XX`; branch `chonk-sc-copilot-cli` in **rl-infra
   `rli-hermes`** off `chonk-sc-hermes` (also created scaffold branch in Gym `.claude/tmp/
   gym-hermes`; **not pushed**). Scaffold patch kept OUT of active `patches/gym/*`. **Not
   fully confirmed by user.**
3. **Harbor masking.** `harbor_mask_infra`, `harbor_mask_agent_timeout`,
   `harbor_mask_context_overflow`, mask no-capture/failed/no-verifier, `_should_mask`. Does
   Copilot CLI's behavior (extra calls, history rewriting, retries, title/summary, MCP,
   retained prompts, JSONL `--output-format json`, `Copilot retains prompts`) preserve
   capture lineage / `harbor_agent` assumptions? **UNVERIFIED.** Does Copilot CLI emit ATIF
   (Harbor `CopilotCli` does) vs no-ATIF (`populate_context_post_run` no-op as
   HermesNemoGym/PiNemoGym)? **UNVERIFIED.**
4. **Token-capture fit for Copilot.** Under Gym `token_id_capture`, rollout usable only if
   model calls form one chain; served-history restoration (Hermes #7231 port) / no reasoning
   re-add (schema 422; fingerprint excludes reasoning); served tool-call ids; `unresolved_
   parent`, `ambiguous_terminal`, `no_records`, `worker_response_missing_commit_coordinates`.
   Can Copilot CLI's calls form one chain? `Copilot CLI retains prompts`. **UNVERIFIED.**
   No capture hook for Copilot here.
5. **`harbor_agent_import_path`.** Exact `harbor_agent_import_path` string + `harbor_agent_name:
   null` + `harbor_agent_kwargs` + `api_base` + `harbor_model_base_url` (`http://127.0.0.1:8000`
   + `/v1`, tunnel) + `model_info` + `sampling_overrides`. **Not wired.**
6. **Name.** `CopilotCliNemoGym`, module `copilot_cli_nemo_gym.py`, `name()`
   `copilot-cli-nemo-gym`, `copilot_pod/`. Confirm. (Harbor already ships `CopilotCli` /
   `copilot-cli`.)
7. **Install / proprietary license.** Copilot CLI proprietary; not open source; not modifying/
   adapting/translating/derivative; not redistributing modified/standalone; retain notices; no
   GitHub trademarks. In-sandbox install vs mounted image; official installer vs container vs
   vendored (NO vendoring); `COPILOT_CONNECTION_TOKEN`. **License/service cleanliness NOT a
   legal opinion; NOT claimed.**
8. **Copilot CLI capabilities.** MCP support; `--output-format json` event shapes; retries /
   history rewriting / title calls / MCP off-switches; max-turns semantics; instruction via
   stdin vs `-p`; `Copilot retains prompts`; data terms. **NOT inspected (not run; no built
   binary; proprietary); UNVERIFIED.**
