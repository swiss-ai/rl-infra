"""Step 0 for runs A and B: resolve a composed config exactly as the SC driver does and validate it.

    python check.py <nemo_rl_dir> <composed.yaml> <expect: a|b> [overrides...]

Mirrors examples/run_grpo_single_controller.py up to setup: load_config, the launcher's
command-line overrides (parse_hydra_overrides), OmegaConf resolve, MasterConfig(**config) (pydantic
model validators), the entrypoint's async_grpo / data_plane checks, then NeMo-RL's own
validate_single_controller_config. The config-only checks of setup_single_controller that run
after it (validation off, data plane, checkpointing, data.use_multiple_dataloader, token capture
prerequisites) need the tokenizer and Ray there, so they are replicated below
(nemo_rl/algorithms/single_controller_utils/setup.py, setup_single_controller).

Paths under /opt/nemo-rl (the clone's mount point in the container) are read from <nemo_rl_dir>.
Packages that are not installed (torch, ray, vllm, transformers, megatron, ... on a login node) are
replaced by inert stubs so the config modules import; they are listed in the output. In the
container nothing is stubbed. CHONK_SC_STUB_ALL=1 stubs everything but the config dependencies
(to emulate a bare login-node venv).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types
import warnings

NEMO_RL_DIR, CFG, EXPECT, *OVERRIDES = sys.argv[1:]
EXPECT = EXPECT.lower()

# ── stubs for heavy runtime packages ────────────────────────────────────────────────────────────

# what the config code itself needs; never stubbed
_REAL = {
    "omegaconf", "hydra", "antlr4", "yaml", "pydantic", "pydantic_core", "typing_extensions",
    "annotated_types", "typing_inspection", "nemo_rl", "_distutils_hack", "packaging",
}
STUBBED: set[str] = set()


class _StubMeta(type):
    def __getattr__(cls, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _stub_class(f"{cls.__name__}.{name}")

    def __getitem__(cls, item):
        return cls

    def __call__(cls, *args, **kwargs):
        # @decorator and @decorator(...) both hand the decorated object back unchanged
        if len(args) == 1 and not kwargs and (callable(args[0]) or isinstance(args[0], type)):
            return args[0]
        return cls

    def __or__(cls, other):
        return cls

    __ror__ = __or__

    def __iter__(cls):
        return iter(())

    def __bool__(cls):
        return False


def _stub_class(name: str) -> type:
    return _StubMeta(name, (), {"__module__": "stub"})


def _lock_versions() -> dict[str, str]:
    """Package versions pinned in the clone's uv.lock, for the stubs' __version__ (version gates)."""
    import re

    try:
        text = open(os.path.join(NEMO_RL_DIR, "uv.lock")).read()
    except OSError:
        return {}
    return {m[1]: m[2].split("+")[0] for m in re.finditer(r'^name = "([^"]+)"\nversion = "([^"]+)"', text, re.M)}


_LOCK = _lock_versions()


class _StubModule(types.ModuleType):
    pass

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        value = _stub_class(f"{self.__name__}.{name}")
        setattr(self, name, value)
        return value


class _StubLoader(importlib.abc.Loader):
    def create_module(self, spec):
        mod = _StubModule(spec.name)
        top = spec.name.split(".")[0]
        mod.__version__ = _LOCK.get(top) or _LOCK.get(top.replace("_", "-")) or "999.0.0"
        mod.__path__ = []  # a package, so `import x.y.z` works
        return mod

    def exec_module(self, module):
        STUBBED.add(module.__name__.split(".")[0])


def _importer() -> str:
    """Module name of the code running the current import statement."""
    f = sys._getframe(2)
    while f is not None:
        name = f.f_globals.get("__name__", "")
        if not (name.startswith(("importlib", "_frozen_importlib")) or name == __name__):
            return name
        f = f.f_back
    return ""


class _StubFinder(importlib.abc.MetaPathFinder):
    """Stubs a package that NeMo-RL (or another stub) imports and that is not installed.

    Only imports made by nemo_rl code or by stubs are considered, so the optional-dependency probes
    (try: import x / except ImportError) of real packages keep failing as they should. Last on
    sys.meta_path, so installed packages win; with CHONK_SC_STUB_ALL=1 first, so every non-config
    package nemo_rl imports is a stub even when installed.
    """

    def find_spec(self, fullname, path, target=None):
        top = fullname.split(".")[0]
        if top in _REAL or top in sys.stdlib_module_names:
            return None
        if top not in STUBBED and not _importer().startswith(("nemo_rl", "stub")):
            return None
        return importlib.machinery.ModuleSpec(fullname, _StubLoader(), is_package=True)


_stub_all = os.environ.get("CHONK_SC_STUB_ALL") == "1"
if _stub_all:
    sys.meta_path.insert(0, _StubFinder())
else:
    sys.meta_path.append(_StubFinder())
sys.path.insert(0, NEMO_RL_DIR)
warnings.simplefilter("always")
warnings.simplefilter("ignore", DeprecationWarning)
warnings.showwarning = lambda m, c, *a, **k: print(f"  WARN  {c.__name__}: {m}")

# ── load + resolve as the driver does ───────────────────────────────────────────────────────────
from omegaconf import OmegaConf  # noqa: E402

import nemo_rl.utils.config as nrl_config  # noqa: E402

_orig_resolve_path = nrl_config.resolve_path


def _resolve_path(base_path, path: str):
    if path.startswith("/opt/nemo-rl/") and not os.path.exists(path):
        path = os.path.join(NEMO_RL_DIR, path[len("/opt/nemo-rl/"):])
    return _orig_resolve_path(base_path, path)


nrl_config.resolve_path = _resolve_path
nrl_config.register_omegaconf_resolvers()

failures: list[str] = []


def fail(msg: str) -> None:
    failures.append(msg)
    print(f"  FAIL  {msg}")


def ok(msg: str) -> None:
    print(f"  ok    {msg}")


try:
    cfg = nrl_config.load_config(CFG)
    if OVERRIDES:
        cfg = nrl_config.parse_hydra_overrides(cfg, OVERRIDES)
    container = OmegaConf.to_container(cfg, resolve=True)
except Exception as e:  # noqa: BLE001
    print(f"  FAIL  load_config / overrides / resolve: {type(e).__name__}: {e}")
    sys.exit(1)
ok(f"load_config + {len(OVERRIDES)} launcher overrides + resolve")

try:
    from nemo_rl.algorithms.single_controller_utils.config import (  # noqa: E402
        MasterConfig,
        validate_single_controller_config,
    )
except Exception as e:  # noqa: BLE001
    import traceback

    traceback.print_exc(limit=-6)
    print(f"  FAIL  cannot import NeMo-RL's SC config module: {type(e).__name__}: {e}")
    if STUBBED:
        print(f"  note  stubbed so far: {', '.join(sorted(STUBBED))}; run inside the container for the full check")
    sys.exit(2)
if STUBBED:
    print(f"  note  stubbed (not installed here): {', '.join(sorted(STUBBED))}")

try:
    mc = MasterConfig(**container)
    ok("MasterConfig(**config) (pydantic validators)")
except Exception as e:  # noqa: BLE001
    fail(f"MasterConfig: {e}")
    sys.exit(1)

# examples/run_grpo_single_controller.py, main()
if mc.grpo is None or mc.grpo.async_grpo is not None:
    fail(f"grpo.async_grpo must be null on SC (got {None if mc.grpo is None else mc.grpo.async_grpo})")
else:
    ok("grpo.async_grpo is null")
if not mc.data_plane.get("enabled", False):
    fail("data_plane.enabled must be true on SC")
else:
    ok("data_plane.enabled")

try:
    validate_single_controller_config(mc)
    ok("validate_single_controller_config")
except Exception as e:  # noqa: BLE001
    fail(f"validate_single_controller_config: {type(e).__name__}: {e}")

# setup_single_controller (single_controller_utils/setup.py), config-only parts
g = mc.grpo
if g.val_period > 0 or g.val_at_start or g.val_at_end:
    fail("SC has no validation: val_period 0, val_at_start/val_at_end false")
ck = mc.checkpointing
if ck["enabled"] and not ck.get("save_data_plane"):
    fail("checkpointing on with the in_order sampler needs checkpointing.save_data_plane: true")
if mc.data["use_multiple_dataloader"]:
    fail("data.use_multiple_dataloader must be false on SC")
gen = mc.policy["generation"]
use_gym = bool(mc.env.get("should_use_nemo_gym"))
if mc.token_capture.enabled:
    if not use_gym:
        fail("token_capture needs env.should_use_nemo_gym")
    if gen["backend"] != "vllm" or not gen["vllm_cfg"]["async_engine"]:
        fail("token_capture needs the vLLM backend with async_engine")
if gen["colocated"]["enabled"]:
    fail("SC needs non-colocated generation")

# ── expectations of the plan (feasibility report sections 1, 5, 6) ──────────────────────────────
a = mc.async_rl
p = mc.policy
cl = mc.cluster
vl = gen["vllm_cfg"]
gen_nodes = gen["colocated"]["resources"]["num_nodes"]
mg = p.get("megatron_cfg") or {}
dpc = mc.data_plane
prompts, gens = g.num_prompts_per_step, g.num_generations_per_prompt

def _get(obj, key):
    """Config sections are dicts (TypedDict) or pydantic models depending on the section."""
    if obj is None:
        return None
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


storage_units = _get(_get(dpc, "simple"), "num_storage_units")
print("  --- resolved")
print(f"  nodes: {cl['num_nodes']} x {cl['gpus_per_node']} GPUs = {cl['num_nodes'] - gen_nodes} trainer + {gen_nodes} vLLM")
print(f"  trainer: megatron {mg.get('enabled')} TP{mg.get('tensor_model_parallel_size')} PP{mg.get('pipeline_model_parallel_size')} "
      f"EP{mg.get('expert_model_parallel_size')}, "
      f"cpu-offload optimizer {(mg.get('optimizer') or {}).get('optimizer_cpu_offload')}")
print(f"  model: {p['model_name']}; output_format {gen.get('output_format')}")
print(f"  vLLM: TP{vl['tensor_parallel_size']} EP{vl['expert_parallel_size']} (vLLM DP {vl['expert_parallel_size'] // vl['tensor_parallel_size']}), "
      f"precision {vl.get('precision')}, "
      f"async_engine {vl['async_engine']}, expose_http_server {vl.get('expose_http_server')}, max_model_len {vl.get('max_model_len')}")
print(f"  grpo: {prompts} prompts x {gens} = {prompts * gens}, train_global_batch_size {p['train_global_batch_size']}, "
      f"steps {g.max_num_steps}, epochs {g.max_num_epochs}, async_grpo {g.async_grpo}")
print(f"  length: max_total_sequence_length {p['max_total_sequence_length']}, max_new_tokens {gen['max_new_tokens']}, "
      f"packing {p['sequence_packing']['enabled']} ({p['sequence_packing'].get('train_mb_tokens')}/{p['sequence_packing'].get('logprob_mb_tokens')})")
print(f"  data_plane: enabled {_get(dpc, 'enabled')}, {_get(dpc, 'impl')}/{_get(dpc, 'backend')}, "
      f"num_storage_units {storage_units}")
print(f"  async_rl: sampler {a.sampler.name} lookahead {a.sampler.max_lookahead_versions}, "
      f"min_groups {a.min_groups_for_streaming_train}, inflight {a.max_inflight_prompts}, buffered {a.max_buffered_rollouts}, "
      f"recompute_kv {a.recompute_kv_cache_after_weight_updates}")
rf = a.rollout_failure
print(f"  rollout_failure: infra {rf.max_infra_attempts_per_prompt}, data {rf.max_data_attempts_per_prompt}, "
      f"skip {rf.max_skipped_prompts}, consecutive drops {rf.max_consecutive_dropped_prompts}, "
      f"nemo_gym.rollout_timeout_s {rf.nemo_gym.rollout_timeout_s}")
print(f"  stall_watchdog: {a.stall_watchdog.stall_timeout_s} s {a.stall_watchdog.stall_action}; "
      f"fleet_health {a.generation_fleet_health.enabled} (restart_dead_shards {a.generation_fleet_health.restart_dead_shards}, "
      f"refit_timeout_s {a.generation_fleet_health.refit_timeout_s})")
print(f"  token_capture: {mc.token_capture.enabled}; gym {use_gym}; validation {g.val_period}/{g.val_at_start}/{g.val_at_end}; "
      f"checkpointing {ck['enabled']}; loss IS correction {_get(mc.loss_fn, 'use_importance_sampling_correction')}")
print(f"  logger.log_dir {mc.logger['log_dir']}")


def expect(name, got, want):
    (ok if got == want else fail)(f"{name} = {got!r}" + ("" if got == want else f", expected {want!r}"))


print("  --- plan")
# runs OV / PV / HV / CV / CX / OH / AG / CC (run-agent-v.sh): the expected values are the launcher's knobs, which
# check.sh exports (common.sh agent_v_defaults) and passes as the same overrides (agent_v_args)
AV = EXPECT in ("ov", "pv", "hv", "cv", "cx", "oh", "ag", "cc")
ENV = os.environ
if AV:
    av_ctx, av_steps, av_prompts = int(ENV["CTX"]), int(ENV["STEPS"]), int(ENV["PROMPTS"])

    def knob(name, default):
        """A long-context knob of common.sh (long_ctx_defaults); empty = the task file's value, `default`."""
        v = ENV.get(name, "")
        return type(default)(v) if v != "" else default

    # the task file's values (envs/harbor-verified-sft.yaml) where a knob is empty, as at the 24k defaults
    av_cp, av_kcp = knob("CP", 1), knob("KCP", 0)
    av_max_new, av_turns = knob("MAX_NEW", 6144), knob("MAX_TURNS", 30)
    av_cap, av_ttl = knob("AGENT_CAP", 1800), knob("TTL", 3600)
# 128K (CTX=131072) runs the 32-node recipe (16 trainer + 16 vLLM) of
# recipes/apertus2-chonk-sft17903-alps-vllm-adamw-tools-32n.yaml; 64K/24K keep 20/12 nodes and 4 vLLM nodes.
av_nodes = (32 if av_ctx > 65536 else 20 if av_ctx > 16384 else 12) if AV else 12
expect("cluster.num_nodes", cl["num_nodes"], av_nodes)
expect("vLLM nodes", gen_nodes, 16 if AV and av_ctx > 65536 else 4)
expect("vLLM TP/EP", (vl["tensor_parallel_size"], vl["expert_parallel_size"]), (1, 4))
expect("vllm_cfg.async_engine", vl["async_engine"], True)
expect("grpo.max_num_steps", g.max_num_steps, av_steps if AV else 3)
expect("sampler", (a.sampler.name, a.sampler.max_lookahead_versions), ("in_order", 0))
expect("one chunk per step (min_groups_for_streaming_train)", a.min_groups_for_streaming_train, prompts)
expect("max_inflight_prompts", a.max_inflight_prompts, prompts)
expect("max_buffered_rollouts", a.max_buffered_rollouts, prompts)
expect("data_plane num_storage_units", storage_units, 2 * cl["num_nodes"])
expect("generation_fleet_health.enabled", a.generation_fleet_health.enabled, False)
expect("checkpointing.enabled", ck["enabled"], False)
expect("stall_action", a.stall_watchdog.stall_action, "abort")
if EXPECT in ("a", "b"):
    expect("trainer PP/EP", (mg.get("pipeline_model_parallel_size"), mg.get("expert_model_parallel_size")), (1, 32))
if EXPECT == "a":
    expect("prompts x generations", (prompts, gens), (32, 16))
    expect("train_global_batch_size", p["train_global_batch_size"], 512)
    expect("max_total_sequence_length", p["max_total_sequence_length"], 2048)
    expect("env.should_use_nemo_gym", use_gym, False)
    expect("token_capture.enabled", mc.token_capture.enabled, False)
else:
    hcfg = mc.env["nemo_gym"]["harbor_agent"]["responses_api_agents"]["harbor_agent"]
    expect("prompts x generations", (prompts, gens), (av_prompts, 8) if AV else (8, 8))
    expect("train_global_batch_size", p["train_global_batch_size"], av_prompts * 8 if AV else 64)
    expect("env.should_use_nemo_gym", use_gym, True)
    expect("token_capture.enabled", mc.token_capture.enabled, True)
    expect("rollout_failure infra/data attempts", (rf.max_infra_attempts_per_prompt, rf.max_data_attempts_per_prompt), (2, 2))
    if EXPECT == "b":
        expect("max_total_sequence_length", p["max_total_sequence_length"], 4096)
        expect("max_new_tokens", gen["max_new_tokens"], 1024)
        expect("rollout_timeout_s", rf.nemo_gym.rollout_timeout_s, 1800)
        expect("stall_timeout_s", a.stall_watchdog.stall_timeout_s, 2100)
    elif AV:
        # run OV: the verified task file (run V) on SC with an in-pod agent (run-agent-v.yaml header)
        osb = mc.env["nemo_gym"]["sandbox"]["opensandbox"]
        kw = hcfg["harbor_agent_kwargs"]
        spo = hcfg["harbor_environment_kwargs"]["sandbox_provider_options"]
        ng = mc.env["nemo_gym"]
        vm = ng["policy_model"]["responses_api_models"]["vllm_model"]
        tun = hcfg["harbor_environment_kwargs"].get("model_tunnel") or {}
        dp = ENV.get("AGENT_V_DP")
        trainer_gpus = (cl["num_nodes"] - gen_nodes) * cl["gpus_per_node"]
        pp = mg.get("pipeline_model_parallel_size") or 1
        tp, cp = mg.get("tensor_model_parallel_size") or 1, mg.get("context_parallel_size") or 1
        expect("trainer PP/EP", (pp, mg.get("expert_model_parallel_size")), (2, 32 if av_ctx > 16384 else 16))
        if dp:
            expect("trainer data-parallel size (GPUs / TP / PP / CP)", trainer_gpus // (tp * pp * cp), int(dp))
            expect("batch is a multiple of the data-parallel size", p["train_global_batch_size"] % int(dp), 0)
        expect("max_total_sequence_length = CTX", p["max_total_sequence_length"], av_ctx)
        expect("packing train/logprob mb tokens = CTX",
               (p["sequence_packing"].get("train_mb_tokens"), p["sequence_packing"].get("logprob_mb_tokens")), (av_ctx, av_ctx))
        if av_ctx > 16384:
            expect("VLLM_ALLOW_LONG_MAX_MODEL_LEN for the vLLM workers (as run-v-24k.sh)",
                   str((vl.get("env_vars") or {}).get("VLLM_ALLOW_LONG_MAX_MODEL_LEN", "")).strip("'\""), "1")
        expect("vllm max_model_len follows CTX", vl.get("max_model_len"), av_ctx)
        expect("max_new_tokens (MAX_NEW)", gen["max_new_tokens"], av_max_new)
        expect("output_format", gen.get("output_format"), "apertus2")
        expect("stop_token_ids", gen.get("stop_token_ids"), [12])
        expect("vllm_cfg.logprobs_mode (see run-s-sft.yaml)", vl.get("logprobs_mode"), "processed_logprobs")
        # long context (common.sh long_ctx_defaults): thinking, context parallelism, trainer memory and NCCL limits
        frame = "apertus2-system-high.json" if ENV.get("THINKING") == "high" else "apertus2-system.json"
        expect(f"system frame (THINKING {ENV.get('THINKING')})", os.path.basename(str(gen.get("system_prompt_file"))), frame)
        expect("thinking_token_budget (none)", gen.get("thinking_token_budget"), None)
        expect("trainer context_parallel_size (CP)", cp, av_cp)
        if av_cp > 1:
            expect("make_sequence_length_divisible_by = 2 x CP", p.get("make_sequence_length_divisible_by"), 2 * av_cp)
        expect("linear_attention_cp_impl (KCP)", (mg.get("model_overrides") or {}).get("linear_attention_cp_impl"),
               "kcp" if av_kcp == 1 else None)
        mev = mg.get("env_vars") or {}
        expect("NRL_CUDA_MEMORY_FRACTION (CAP)", str(mev.get("NRL_CUDA_MEMORY_FRACTION", "")).strip("'\""), ENV.get("CAP", ""))
        expect("NRL_NCCL_TIMEOUT_MINUTES (NCCL_MIN)", str(mev.get("NRL_NCCL_TIMEOUT_MINUTES", "")).strip("'\""), ENV.get("NCCL_MIN", ""))
        # normpath both: the config concatenates ${oc.env:SCRATCH}/models/..., and CSCS's SCRATCH ends in '/'
        expect("model is the SFT export staged by the launcher (SFT_CKPT)", os.path.normpath(p["model_name"]),
               os.path.normpath(os.path.join(ENV.get("SCRATCH", ""), "models", os.path.basename(ENV.get("SFT_MODEL_DIR", "")))))
        # one prompt group, worst case: two pod creates (<= 1800 s each) + agent cap + verifier cap 1200 s
        expect("rollout_timeout_s (run-agent-v.yaml; AGENT_CAP + 4800)", rf.nemo_gym.rollout_timeout_s, av_cap + 4800)
        expect("stall_timeout_s (rollout_timeout_s + 300)", a.stall_watchdog.stall_timeout_s, av_cap + 5100)
        expect("training rows: the filtered verified rows", mc.data["train"]["data_path"], ENV.get("AGENT_V_TRAIN"))
        expect("dataset alias verified -> HARBOR_ROOT/tasks",
               (hcfg["harbor_datasets"].get("verified") or {}).get("local_dataset_path"), f"{ENV.get('HARBOR_ROOT')}/tasks")
        expect("image_auth: credentials file for rl-registry only, no password in the config",
               ("image_auth" in spo, spo.get("image_auth_file"), spo.get("image_auth_registry")),
               (False, ENV.get("RL_REGISTRY_CRED_FILE"), "rl-registry.swissai.svc.cscs.ch"))
        expect("secure_access", spo.get("secure_access"), True)
        expect("registry_cred_file", mc.get("registry_cred_file") if isinstance(mc, dict) else getattr(mc, "registry_cred_file", None),
               ENV.get("RL_REGISTRY_CRED_FILE"))
        expect("OpenSandbox key only as a file path (api_key null)", (osb["connection"].get("api_key"), bool(osb["connection"].get("api_key_file"))), (None, True))
        expect("use_server_proxy (GATEWAY_PROXY)", osb["connection"].get("use_server_proxy"), ENV.get("GATEWAY_PROXY") == "1")
        expect("create.deadline_s (Gym 0042)", (osb.get("create") or {}).get("deadline_s"), 1200)
        expect("pod label run = NEMO_GYM_RUN_ID (the reaper's filter)", osb["attribution"].get("run"), ENV.get("NEMO_GYM_RUN_ID"))
        expect("pod label harbor-dataset", (hcfg["harbor_environment_kwargs"].get("sandbox_metadata") or {}).get("harbor-dataset"), "verified")
        expect("harbor concurrency = SANDBOXES", hcfg["concurrency"], int(ENV["SANDBOXES"]))
        expect("harbor agent / verifier max timeout (AGENT_CAP)",
               (hcfg.get("harbor_agent_max_timeout"), hcfg.get("harbor_verifier_max_timeout")), (av_cap, 1200))
        ttl = hcfg["harbor_environment_kwargs"].get("sandbox_ttl_s")
        expect("sandbox_ttl_s (TTL)", ttl, av_ttl)
        (ok if ttl >= av_cap + 1200 else fail)(f"sandbox_ttl_s {ttl} >= agent cap + verifier cap {av_cap + 1200}")
        expect("harbor_environment_build_timeout_multiplier", hcfg.get("harbor_environment_build_timeout_multiplier"), 5.0)
        expect("harbor_mask_infra (Gym 0043)", hcfg.get("harbor_mask_infra"), True)
        expect("harbor_mask_agent_timeout (MASK_AGENT_TIMEOUT, rule ii)", bool(hcfg.get("harbor_mask_agent_timeout")),
               ENV.get("MASK_AGENT_TIMEOUT") == "1")
        expect("harbor_mask_context_overflow (MASK_OVERFLOW, rule i, Gym 0045)", bool(hcfg.get("harbor_mask_context_overflow")),
               ENV.get("MASK_OVERFLOW") == "1")
        expect("harbor_jobs_dir", hcfg.get("harbor_jobs_dir"), ENV.get("AGENT_V_JOBS"))
        expect("model URL is the tunnel's pod end", (hcfg.get("harbor_model_base_url"), tun.get("pod_port")),
               ("http://127.0.0.1:8000", 8000))
        expect("chisel dir", tun.get("chisel_dir"), ENV.get("CHISEL_DIR"))
        expect("chisel in the pod: Breithorn's mount (Gym 0049)", (tun.get("pod_install"), tun.get("pod_binary")),
               ("mounted", f"/opt/rl-tools/chisel/{ENV.get('CHISEL_VERSION') or '1.12.0'}/chisel"))
        expect("harbor_agent_name null", hcfg.get("harbor_agent_name"), None)
        expect("max_turns (MAX_TURNS)", kw.get("max_turns"), av_turns)
        expect("interleaved_thinking", kw.get("interleaved_thinking"), False)
        expect("model_info (context, per-turn output)",
               (kw["model_info"]["max_input_tokens"], kw["model_info"]["max_output_tokens"]), (av_ctx, av_max_new))
        if EXPECT == "ov":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "OpenCodeNemoGym")
            expect("OpenCode version / install / binary (Gym 0049: Breithorn's mount)",
                   (kw.get("version"), kw.get("opencode_install"), kw.get("opencode_bin")),
                   ("1.17.11", "mounted", "/opt/rl-tools/opencode/1.17.11/opencode"))
            expect("opencode_workdir unset (the task's WORKDIR, run-ov.yaml)", kw.get("opencode_workdir"), None)
            expect("OpenCode timeout (OPENCODE_TIMEOUT_SEC, default agent cap - 60)", kw.get("opencode_timeout_sec"),
                   int(ENV.get("OPENCODE_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("opencode_timeout_sec") < av_cap else fail)(
                f"OpenCode timeout {kw.get('opencode_timeout_sec')} < agent cap {av_cap}")
        if EXPECT == "pv":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "PiNemoGym")
            expect("pi version (Gym 0051: settings checked against 1.5.2)", kw.get("version"), "1.5.2")
            expect("pi install / binary (Gym 0052: Breithorn's mount)", (kw.get("pi_install"), kw.get("pi_bin")),
                   ("mounted", "/opt/rl-tools/pi/1.5.2/pi/pi"))
            expect("pi_workdir unset (the task's WORKDIR, run-pv.yaml)", kw.get("pi_workdir"), None)
            expect("pi timeout (PI_TIMEOUT_SEC, default agent cap - 60)", kw.get("pi_timeout_sec"),
                   int(ENV.get("PI_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("pi_timeout_sec") < av_cap else fail)(
                f"pi timeout {kw.get('pi_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode kwargs", sorted(k for k in kw if k.startswith("opencode_")), [])
        if EXPECT == "hv":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "HermesNemoGym")
            expect("Hermes version (Gym 0053: config checked against 0.23.6)", kw.get("version"), "0.23.6")
            expect("Hermes install / binary (Gym 0053: the agent-image-volumes mount)",
                   (kw.get("hermes_install"), kw.get("hermes_bin")),
                   ("mounted", "/opt/rl-tools/hermes/0.23.6/bin/hermes"))
            expect("hermes_workdir unset (the task's WORKDIR, run-hv.yaml)", kw.get("hermes_workdir"), None)
            expect("Hermes timeout (HERMES_TIMEOUT_SEC, default agent cap - 60)", kw.get("hermes_timeout_sec"),
                   int(ENV.get("HERMES_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("hermes_timeout_sec") < av_cap else fail)(
                f"Hermes timeout {kw.get('hermes_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode / pi kwargs",
                   sorted(k for k in kw if k.startswith(("opencode_", "pi_"))), [])
        if EXPECT == "cv":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "CopilotCliNemoGym")
            expect("Copilot CLI version (Gym 0055: bundle checked against 1.0.121)", kw.get("version"), "1.0.121")
            expect("Copilot CLI install / binary (Gym 0055: the agent-image-volumes mount)",
                   (kw.get("copilot_install"), kw.get("copilot_bin")),
                   ("mounted", "/opt/rl-tools/copilot/1.0.121/copilot"))
            expect("copilot_workdir unset (the task's WORKDIR, run-cv.yaml)", kw.get("copilot_workdir"), None)
            expect("Copilot CLI timeout (COPILOT_TIMEOUT_SEC, default agent cap - 60)", kw.get("copilot_timeout_sec"),
                   int(ENV.get("COPILOT_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("copilot_timeout_sec") < av_cap else fail)(
                f"Copilot CLI timeout {kw.get('copilot_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode / pi / hermes kwargs",
                   sorted(k for k in kw if k.startswith(("opencode_", "pi_", "hermes_"))), [])
        if EXPECT == "cx":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "CodexNemoGym")
            expect("Codex version (Gym 0056: adapter checked against rust-v0.174.0)", kw.get("version"), "0.174.0")
            expect("Codex install / binary (Gym 0056: the agent-image-volumes mount)",
                   (kw.get("codex_install"), kw.get("codex_bin")),
                   ("mounted", "/opt/rl-tools/codex/0.174.0/codex"))
            expect("codex_workdir unset (the task's WORKDIR, run-cx.yaml)", kw.get("codex_workdir"), None)
            expect("Codex timeout (CODEX_TIMEOUT_SEC, default agent cap - 60)", kw.get("codex_timeout_sec"),
                   int(ENV.get("CODEX_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("codex_timeout_sec") < av_cap else fail)(
                f"Codex timeout {kw.get('codex_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode / pi / hermes / copilot kwargs",
                   sorted(k for k in kw if k.startswith(("opencode_", "pi_", "hermes_", "copilot_"))), [])
            # Gym 0057 (opt-in): Codex CLI always sends Responses-only request fields
            expect("vllm_model ignore_unsupported_responses_fields (Gym 0057, Codex request fields)",
                   vm.get("ignore_unsupported_responses_fields"), True)

        if EXPECT == "oh":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "OpenHandsNemoGym")
            expect("OpenHands version (Gym 0059: bundle checked against 1.66.0)", kw.get("version"), "1.66.0")
            expect("OpenHands install / bundle root (Gym 0059: the agent-image-volumes mount)",
                   (kw.get("openhands_install"), kw.get("openhands_install_dir")),
                   ("mounted", "/opt/rl-tools/openhands/1.66.0"))
            expect("openhands_workdir unset (the task's WORKDIR, run-oh.yaml)", kw.get("openhands_workdir"), None)
            expect("OpenHands timeout (OPENHANDS_TIMEOUT_SEC, default agent cap - 60)", kw.get("openhands_timeout_sec"),
                   int(ENV.get("OPENHANDS_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("openhands_timeout_sec") < av_cap else fail)(
                f"OpenHands timeout {kw.get('openhands_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode / pi / hermes / copilot / codex kwargs",
                   sorted(k for k in kw if k.startswith(("opencode_", "pi_", "hermes_", "copilot_", "codex_"))), [])
        if EXPECT == "ag":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "AntigravityNemoGym")
            expect("Antigravity CLI version (Gym 0071: flags and requests checked against 1.5.30)", kw.get("version"), "1.5.30")
            if ENV.get("ANTIGRAVITY_INSTALL", "mounted") == "upload":
                # until the image is mounted: the release archive fetch-antigravity.sh stages, uploaded into each pod
                expect("Antigravity CLI install / archive dir (Gym 0071: upload, fetch-antigravity.sh)",
                       (kw.get("antigravity_install"), kw.get("antigravity_archive_dir")),
                       ("upload", ENV.get("ANTIGRAVITY_DIR") or f"{ENV.get('SCRATCH')}/antigravity"))
            else:
                expect("Antigravity CLI install / binary (Gym 0071: the agent-image-volumes mount)",
                       (kw.get("antigravity_install"), kw.get("antigravity_bin")),
                       ("mounted", "/opt/rl-tools/antigravity/1.5.30/agy"))
            expect("antigravity_workdir unset (the task's WORKDIR, run-ag.yaml)", kw.get("antigravity_workdir"), None)
            expect("Antigravity CLI timeout (ANTIGRAVITY_TIMEOUT_SEC, default agent cap - 60)", kw.get("antigravity_timeout_sec"),
                   int(ENV.get("ANTIGRAVITY_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("antigravity_timeout_sec") < av_cap else fail)(
                f"Antigravity CLI timeout {kw.get('antigravity_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode / pi / hermes / copilot / codex / openhands kwargs",
                   sorted(k for k in kw if k.startswith(("opencode_", "pi_", "hermes_", "copilot_", "codex_", "openhands_"))), [])
            # Gym 0070: the CLI re-samples a MAX_TOKENS reply and answers an empty one with "try again" without bound;
            # a context-length 400 makes it exit instead of the empty placeholder
            expect("vllm_model gemini_end_turn_on_cut_or_empty (Gym 0070, a cut or empty reply ends the episode)",
                   vm.get("gemini_end_turn_on_cut_or_empty"), True)
            expect("vllm_model propagate_context_overflow_errors (a context-length 400 ends the CLI's run)",
                   vm.get("propagate_context_overflow_errors"), True)
        if EXPECT == "cc":
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "ClaudeCodeNemoGym")
            expect("Claude Code version (Gym 0072: probed against 2.1.326)", kw.get("version"), "2.1.326")
            expect("Claude Code binary (Gym 0072: the agent-image-volumes mount)", kw.get("claude_bin"),
                   "/opt/rl-tools/claude-code/2.1.326/claude")
            expect("Claude Code profile (CC_PROFILE)", kw.get("claude_profile"), ENV.get("CC_PROFILE") or "default")
            expect("claude_workdir unset (the task's WORKDIR, run-cc.yaml)", kw.get("claude_workdir"), None)
            expect("Claude Code timeout (CC_TIMEOUT_SEC, default agent cap - 60)", kw.get("claude_timeout_sec"),
                   int(ENV.get("CC_TIMEOUT_SEC") or av_cap - 60))
            (ok if kw.get("claude_timeout_sec") < av_cap else fail)(
                f"Claude Code timeout {kw.get('claude_timeout_sec')} < agent cap {av_cap}")
            expect("no OpenCode / pi / hermes / copilot / codex / openhands / antigravity kwargs",
                   sorted(k for k in kw if k.startswith(
                       ("opencode_", "pi_", "hermes_", "copilot_", "codex_", "openhands_", "antigravity_"))), [])
            expect("late_system_messages_as_user (Gym 0074, Apertus 2 takes system messages only first)",
                   vm.get("late_system_messages_as_user"), True)
        expect("sampling_overrides = train profile",
               dict(vm.get("sampling_overrides") or {}),
               {"temperature": gen["temperature"], "top_p": gen["top_p"], "max_tokens": gen["max_new_tokens"]})
        expect("stop_token_ids travel with each request", (vm.get("extra_body") or {}).get("stop_token_ids"), [12])
        expect("uses_interleaved_reasoning (workaround, job 5316800)", vm.get("uses_interleaved_reasoning"), False)
        cap = str(ng.get("model_call_capture_dir") or "")
        expect("Gym model-call capture (MODEL_CALLS), dir next to the trial dirs",
               (ng.get("observability_enabled"), cap), (ENV.get("MODEL_CALLS") == "1", f"{ENV.get('AGENT_V_JOBS')}/model-calls"))
    else:
        # run S: main's SFT layout and format (recipes/apertus2-chonk-sft-vllm-adamw-tools.yaml,
        # envs/harbor-osb-sft.yaml) with run-s-sft.yaml on top
        osb = mc.env["nemo_gym"]["sandbox"]["opensandbox"]
        kw = hcfg["harbor_agent_kwargs"]
        spo = hcfg["harbor_environment_kwargs"]["sandbox_provider_options"]
        expect("image_auth: credentials file for rl-registry only, no password in the config",
               ("image_auth" in spo, spo.get("image_auth_file"), spo.get("image_auth_registry")),
               (False, os.environ.get("RL_REGISTRY_CRED_FILE"), "rl-registry.swissai.svc.cscs.ch"))
        expect("trainer PP/EP", (mg.get("pipeline_model_parallel_size"), mg.get("expert_model_parallel_size")), (2, 16))
        expect("vLLM precision", vl.get("precision"), "fp8")
        expect("max_total_sequence_length", p["max_total_sequence_length"], 16384)
        expect("max_new_tokens", gen["max_new_tokens"], 6144)
        expect("output_format", gen.get("output_format"), "apertus2")
        expect("stop_token_ids", gen.get("stop_token_ids"), [12])
        # forced thinking-budget tokens: processed_logprobs keeps them out of the gradient via IS (see run-s-sft.yaml)
        expect("vllm_cfg.logprobs_mode (see run-s-sft.yaml)", vl.get("logprobs_mode"), "processed_logprobs")
        expect("loss IS correction (masks forced tokens under processed_logprobs)", _get(mc.loss_fn, "use_importance_sampling_correction"), True)
        expect("model is the SFT export staged by run-s.sh", p["model_name"].endswith("/models/chonk-lc-16k-v0.1-ep1-iter_0019374"), True)
        expect("rollout_timeout_s", rf.nemo_gym.rollout_timeout_s, 3000)
        expect("stall_timeout_s", a.stall_watchdog.stall_timeout_s, 3300)
        expect("interleaved_thinking", kw.get("interleaved_thinking"), False)
        expect("OpenSandbox key only as a file path (api_key null)", (osb["connection"].get("api_key"), bool(osb["connection"].get("api_key_file"))), (None, True))
        expect("pod label run = NEMO_GYM_RUN_ID (the reaper's filter)", osb["attribution"].get("run"), os.environ.get("NEMO_GYM_RUN_ID"))
        expect("pod label user = NEMO_GYM_USER", osb["attribution"].get("user"), os.environ.get("NEMO_GYM_USER"))
        expect("dataset alias swe_lego (run B's rows)", "swe_lego" in hcfg["harbor_datasets"], True)
        if EXPECT in ("o", "w"):
            # run-s.sh AGENT=opencode: OpenCode in the pod through the tunnel (run-s-opencode.yaml);
            # w: TASKS=swe-lego (run-s-swe-lego.yaml: /testbed, 1740 s under the 1800 s agent cap)
            swe = EXPECT == "w"
            ng = mc.env["nemo_gym"]
            vm = ng["policy_model"]["responses_api_models"]["vllm_model"]
            tun = hcfg["harbor_environment_kwargs"].get("model_tunnel") or {}
            expect("agent", hcfg.get("harbor_agent_import_path", "").rsplit(":", 1)[-1], "OpenCodeNemoGym")
            expect("harbor_agent_name null", hcfg.get("harbor_agent_name"), None)
            expect("model URL is the tunnel's pod end", (hcfg.get("harbor_model_base_url"), tun.get("pod_port")),
                   ("http://127.0.0.1:8000", 8000))
            expect("OpenCode version / install / binary (Gym 0049: Breithorn's mount)",
                   (kw.get("version"), kw.get("opencode_install"), kw.get("opencode_bin")),
                   ("1.17.11", "mounted", "/opt/rl-tools/opencode/1.17.11/opencode"))
            expect("opencode_workdir", kw.get("opencode_workdir"), "/testbed" if swe else "/app")
            expect("OpenCode timeout below the agent timeout", kw.get("opencode_timeout_sec"), 1740 if swe else 870)
            expect("harbor agent / verifier max timeout",
                   (hcfg.get("harbor_agent_max_timeout"), hcfg.get("harbor_verifier_max_timeout")), (1800, 1200))
            if swe:
                expect("tasks are SWE-Lego (HARBOR_ROOT)", "swe_lego_v05" in os.environ.get("HARBOR_ROOT", ""), True)
                expect("pod label harbor-dataset",
                       (hcfg["harbor_environment_kwargs"].get("sandbox_metadata") or {}).get("harbor-dataset"),
                       "swe-lego")
            expect("model_info (context, per-turn output)",
                   (kw["model_info"]["max_input_tokens"], kw["model_info"]["max_output_tokens"]), (16384, 6144))
            # OpenCode sends neither temperature nor top_p for this model id
            expect("sampling_overrides = train profile",
                   dict(vm.get("sampling_overrides") or {}),
                   {"temperature": gen["temperature"], "top_p": gen["top_p"], "max_tokens": gen["max_new_tokens"]})
            expect("stop_token_ids travel with each request", (vm.get("extra_body") or {}).get("stop_token_ids"), [12])
            # LIMITATION (run-s-opencode.yaml header): echoed thinking is dropped, not sent as `reasoning`
            expect("uses_interleaved_reasoning (workaround, job 5316800)", vm.get("uses_interleaved_reasoning"), False)
            cap = str(ng.get("model_call_capture_dir") or "")
            expect("Gym model-call capture on, absolute dir",
                   (ng.get("observability_enabled"), cap.startswith("/")), (True, True))
    conc = hcfg["concurrency"]
    (ok if conc >= a.max_inflight_prompts * gens else fail)(
        f"harbor concurrency {conc} >= max_inflight_prompts x generations {a.max_inflight_prompts * gens}")
    print(f"  harbor: max_turns {hcfg['harbor_agent_kwargs']['max_turns']}, agent/verifier max timeout "
          f"{hcfg['harbor_agent_max_timeout']}/{hcfg['harbor_verifier_max_timeout']}, jobs {hcfg['harbor_jobs_dir']}")


if failures:
    print(f"  => {len(failures)} failure(s)")
    sys.exit(1)
print("  => config OK")
