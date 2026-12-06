# Scaffold: `github/copilot-cli` as a NeMo Gym `harbor_agent` harness — **NOT WIRED, NOT USED, NOT WORKING**

**SCAFFOLD-ONLY / THROWAWAY.** This directory is a placeholder, not an integration. It does
**not** run GitHub Copilot CLI, does **not** train, does **not** use any Copilot output, is
**not** added to any run launcher (`run-agent-v.sh` / `common.sh` / `check.sh` / `check.py`
unchanged), is **not** applied (`setup-gym.sh` applies only `backends/nemo-rl/apertus2/patches/gym/*.patch`;
this patch is **not** in that set), and is **not** run on a cluster. **No cluster smoke.**

## What this is

- `0054-scaffold-copilot-cli-nemo-gym.patch`: a re-exported `git format-patch` (scaffold
  commit in the Gym working tree `nemo-gym/`, `.claude/tmp/gym-hermes` branch
  `chonk-sc-copilot-cli`, on `hermes-stack`) adding:
  - `responses_api_agents/harbor_agent/custom_agents/copilot_cli_nemo_gym.py`
    (`CopilotCliNemoGym(CopilotCli)` **stub** matching the Harbor `CustomAgent` contract;
    `check_model_credentials` no-op as `HermesNemoGym`; BYOK `copilot_env`; `install`/`run`
    stubs raise; `populate_context_post_run` no-op; `harbor_agent_import_path` =
    `responses_api_agents.harbor_agent.custom_agents.copilot_cli_nemo_gym:CopilotCliNemoGym`),
  - `responses_api_agents/harbor_agent/custom_agents/copilot_pod/install-copilot-cli.sh.j2`
    (**install stub**; exits 1; TODO) + `copilot_pod/README.md`,
  - `responses_api_agents/harbor_agent/custom_agents/test_copilot_cli_nemo_gym.py`
    (scaffold `pytest`, same style; **not a claim it works**).
- See `TODO.md` for open questions + a TODO list. Findings recorded in
  `.claude/HANDOFF.md` (§8 Copilot CLI).

## Which repo the real change belongs in (ruling)

**Custom-agent code lives in NeMo Gym** (`nemo-gym/`, `responses_api_agents/harbor_agent/custom_agents/`),
**not** in this repo. Real pattern: author `copilot_cli_nemo_gym.py` + `copilot_pod/` + tests
in a Gym working tree/branch, **re-export `git format-patch`** into rl-infra
`backends/nemo-rl/apertus2/patches/gym/NNNN-*.patch`, and on an rl-infra `chonk-sc-*` branch
(**here: `chonk-sc-copilot-cli` off `chonk-sc-hermes`**) add that patch + (separately,
**NOT** done here) an `experiments/...` overlay + `run-agent-v.sh`/`common.sh`/`check.sh`/
`check.py` wiring + `harbor_agent_import_path`. Currently `setup-gym.sh` would apply every
`patches/gym/*.patch`; **this scaffold patch is deliberately NOT in that set.** Next patch
number on `chonk-sc-hermes` is **0054** (chonk-sc-hermes has 53); **not** reserved/applied.

## License — NOT A LEGAL OPINION, NOT claiming cleanliness

**GitHub Copilot CLI (`github.com/github/copilot-cli`) is a SEPARATE PROPRIETARY product, NOT
open source.** We do **not** modify/adapt/translate/fork/vendor/redistribute Copilot CLI
(itself, modified or standalone); we retain its license + notices; **no GitHub trademarks**;
nothing here is a derivative work of Copilot CLI (this scaffold is original Apache-2.0 code
that only *references* it as a separate runtime, which is **not** installed here). Copilot
**service** terms are separate + plan-specific (active subscription + `Copilot Requests`;
GitHub auth `/login` / `GH_TOKEN` / `GITHUB_TOKEN` / `COPILOT_CONNECTION_TOKEN`); **whether
active Copilot subscription + `Copilot Requests` + GitHub auth are required in pure-BYOK
mode is UNVERIFIED.** Copilot CLI retains prompts (service data terms). **Not using outputs
for training.** See `.claude/HANDOFF.md`. **NOT A LEGAL OPINION.**

## BYOK wiring recorded (not executed, not verified)

`COPILOT_PROVIDER_TYPE=openai`, `COPILOT_PROVIDER_BASE_URL` (**presence activates BYOK**;
**not** `providers.json` alone; base-url **always** set — `--model` w/o base-url silently
substitutes subscription model, issue #5343), `COPILOT_MODEL`, `COPILOT_PROVIDER_API_KEY`
(**omit** if no auth). OpenAI-compatible incl vLLM / Ollama / Azure / Anthropic / local.
Point at `policy_model` vLLM `http://127.0.0.1:8000/v1`, **no API key**; `COPILOT_MODEL=policy`
(Gym model server replaces request model). `COPILOT_PROVIDER_WIRE_API=completions` (Harbor's
`CopilotCli`) relevant; **not** asserted. Container `ghcr.io/github/copilot-cli` +
`COPILOT_CONNECTION_TOKEN`; SDK. `CopilotCli.check_model_credentials` normally
`require_api_key_for_default_endpoint`; we no-op it; Copilot-service auth UNVERIFIED.
