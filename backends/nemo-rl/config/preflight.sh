#!/bin/bash
# Checks a NeMo-RL config before submission, on the login node (yq v3, no Python):
# parses every file of its `defaults` chain, merges them with the command-line
# overrides, prints the settings that matter for a run and fails on known mistakes
# and on a missing dataset file. Interpolations (${...}) stay unresolved, except
# ${oc.env:...} in dataset paths. launch.sh runs it before sbatch.
#
# Usage: preflight.sh <config> <num_nodes> [overrides...]   (env: NEMO_RL_DIR, JOB_TIME, SCRIPT)
set -uo pipefail
CONFIG=$1; NODES=$2; shift 2
TMP="$(mktemp -d)"; trap 'rm -rf "${TMP}"' EXIT
errors=0; warnings=0
err()  { echo "  ERROR: $*"; errors=$((errors + 1)); }
warn() { echo "  WARNING: $*"; warnings=$((warnings + 1)); }

# Container paths of upstream recipes map to the NeMo-RL clone.
host_path() { [[ "$1" == /opt/nemo-rl/* ]] && echo "${NEMO_RL_DIR}/${1#/opt/nemo-rl/}" || echo "$1"; }

# Resolve `defaults` as NeMo-RL does: each parent is resolved on its own, the parents are
# merged in list order (later wins), then the file itself goes on top. Entries are relative
# to their file's directory. _config_merge (config.sh) applies NeMo-RL's _override_ rule.
# shellcheck source=config.sh
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
chain=()
resolve() {
  local f=$1 out=$2 d p base part
  [[ -f "$f" ]] || { echo "ERROR: config file not found: $f"; exit 1; }
  if ! yq r "$f" >/dev/null 2>"${TMP}/err"; then
    echo "ERROR: $f does not parse: $(cat "${TMP}/err")"; exit 1
  fi
  chain+=("$f")
  base="$(mktemp -p "${TMP}")"; echo "{}" > "${base}"
  for d in $(yq r "$f" defaults 2>/dev/null | sed 's/^- //'); do
    [[ "$d" == /* ]] && p="$(host_path "$d")" || p="$(dirname "$f")/$d"
    part="$(mktemp -p "${TMP}")"
    resolve "$p" "${part}"
    _config_merge "${base}" "${part}"
  done
  _config_merge "${base}" "$f"
  yq d -i "${base}" defaults
  mv "${base}" "${out}"
}
merged="${TMP}/merged.yaml"
resolve "$(host_path "${CONFIG}")" "${merged}"
new_keys=()
for o in "$@"; do
  [[ "$o" == *=* ]] || continue
  key="${o%%=*}"
  if [[ "${key}" == +* ]]; then
    key="${key#+}"
  elif [[ -z "$(yq r "${merged}" "${key}")" ]]; then
    new_keys+=("${key}")
  fi
  yq w -i "${merged}" "${key}" "${o#*=}"
done
r() { yq r "${merged}" "$1"; }

echo "== preflight: $(basename "${CONFIG}") ($(( ${#chain[@]} )) files: $(for f in "${chain[@]}"; do basename "$f"; done | tr '\n' ' '))"
gen_nodes=$(r policy.generation.colocated.resources.num_nodes)
# null on one node with its GPUs split between trainer and vLLM (run.sh size <n>g+<m>g).
[[ "${gen_nodes}" =~ ^[0-9]+$ ]] || gen_nodes=""
colocated=$(r policy.generation.colocated.enabled)
train_nodes=${NODES}
[[ "${colocated}" == false ]] && train_nodes=$(( NODES - ${gen_nodes:-0} ))
# LLM judges on nodes of their own (env.judge_pool, env.extra_judge_pools): NeMo-RL takes them out
# of the same total.
judge_nodes=$(r env.judge_pool.num_nodes)
[[ "${judge_nodes}" =~ ^[0-9]+$ ]] || judge_nodes=0
for extra_nodes in $(r 'env.extra_judge_pools.*.num_nodes'); do
  judge_nodes=$(( judge_nodes + extra_nodes ))
done
train_nodes=$(( train_nodes - judge_nodes ))
megatron=$(r policy.megatron_cfg.enabled)
# NeMo-RL 4ffad65 renamed dtensor_cfg to automodel_cfg and enables it by default; with Megatron on, a leftover
# dtensor_cfg is ignored and both trainers end up enabled.
[[ "${megatron}" == true && "$(r policy.automodel_cfg.enabled)" == true ]] \
  && err "policy.megatron_cfg and policy.automodel_cfg are both enabled; set policy.automodel_cfg.enabled: false (dtensor_cfg is its old name)"
[[ -n "$(r policy.dtensor_cfg)" && "$(r policy.dtensor_cfg)" != null ]] \
  && err "policy.dtensor_cfg is renamed policy.automodel_cfg in NeMo-RL 4ffad65 (and _v2 is gone)"
prompts=$(r grpo.num_prompts_per_step); gens=$(r grpo.num_generations_per_prompt)
gbs=$(r policy.train_global_batch_size); maxlen=$(r policy.max_total_sequence_length)
packing=$(r policy.sequence_packing.enabled)
mb_tokens=$(r policy.sequence_packing.train_mb_tokens); lp_tokens=$(r policy.sequence_packing.logprob_mb_tokens)
async=$(r grpo.async_grpo.enabled)
backend=$(r policy.generation.backend)
g() { r "policy.generation.mcore_generation_config.$1"; }
gen_tp=$(g tensor_model_parallel_size); gen_tp=${gen_tp:-$(r policy.megatron_cfg.tensor_model_parallel_size)}
gen_pp=$(g pipeline_model_parallel_size); gen_pp=${gen_pp:-$(r policy.megatron_cfg.pipeline_model_parallel_size)}
gen_ep=$(g expert_model_parallel_size); gen_ep=${gen_ep:-$(r policy.megatron_cfg.expert_model_parallel_size)}
gen_dispatcher=$(g moe_token_dispatcher_type); gen_dispatcher=${gen_dispatcher:-$(r policy.megatron_cfg.moe_token_dispatcher_type)}
gen_deepep=$(g moe_enable_deepep); gen_deepep=${gen_deepep:-$(r policy.megatron_cfg.moe_enable_deepep)}
echo "  nodes: ${NODES} = ${train_nodes} train + ${gen_nodes:-0} generation$( (( judge_nodes > 0 )) && echo " + ${judge_nodes} judge") (colocated: ${colocated})"
if [[ "${backend}" == megatron ]]; then
  echo "  generation: megatron TP${gen_tp} PP${gen_pp} EP${gen_ep}, dispatcher ${gen_dispatcher} (deepep ${gen_deepep}), buffer $(g buffer_size_gb) GB, max requests $(g max_requests), cuda graphs $(g cuda_graph_impl)/$(g inference_cuda_graph_scope), kv cache $(g kv_cache_management_mode), logprobs $(g logprobs_mode), refit $(r policy.generation.refit_transport)"
else
  echo "  generation: ${backend} TP$(r policy.generation.vllm_cfg.tensor_parallel_size) EP$(r policy.generation.vllm_cfg.expert_parallel_size), async engine $(r policy.generation.vllm_cfg.async_engine), enforce eager $(r policy.generation.vllm_cfg.enforce_eager), prefix caching $(v=$(r policy.generation.vllm_cfg.enable_prefix_caching); echo "${v:-on (NeMo-RL default)}"), gpu mem $(r policy.generation.vllm_cfg.gpu_memory_utilization)"
  echo "  vllm memory: gpu_memory_utilization $(r policy.generation.vllm_cfg.gpu_memory_utilization)"
fi
echo "  trainer: $([[ "${megatron}" == true ]] && echo "megatron TP$(r policy.megatron_cfg.tensor_model_parallel_size) PP$(r policy.megatron_cfg.pipeline_model_parallel_size) EP$(r policy.megatron_cfg.expert_model_parallel_size) CP$(r policy.megatron_cfg.context_parallel_size), dispatcher $(r policy.megatron_cfg.moe_token_dispatcher_type) (deepep $(r policy.megatron_cfg.moe_enable_deepep)), activation ckpt $(r policy.megatron_cfg.activation_checkpointing), lr $(r policy.megatron_cfg.optimizer.lr), warmup $(r policy.megatron_cfg.scheduler.lr_warmup_iters) from $(r policy.megatron_cfg.scheduler.lr_warmup_init)" || echo "dtensor, lr $(r policy.optimizer.kwargs.lr)")"
echo "  batch: ${prompts} prompts x ${gens} = $(( prompts * gens )) samples, global batch ${gbs} ($(( prompts * gens / gbs )) optimizer steps), micro-batch $(r policy.train_micro_batch_size)"
echo "  length: total ${maxlen}, new tokens $(r policy.generation.max_new_tokens), packing ${packing} (train ${mb_tokens}, logprob ${lp_tokens} tokens)"
echo "  grpo: ${max_steps:=$(r grpo.max_num_steps)} steps, val every $(r grpo.val_period) (start $(r grpo.val_at_start), end $(r grpo.val_at_end)), async ${async} (age $(r grpo.async_grpo.max_trajectory_age_steps), in-flight $(r grpo.async_grpo.in_flight_weight_updates))"
# Validation on (any of the three) with no data.validation: NeMo-RL stops in setup unless a training dataset brings
# its own validation split (a few built-in ones do), hence a warning.
if [[ "$(r grpo.val_period)" =~ ^[1-9] || "$(r grpo.val_at_start)" == true || "$(r grpo.val_at_end)" == true ]] \
    && [[ -z "$(r data.validation | grep -v '^null$')" ]]; then
  warn "validation is on (val_period $(r grpo.val_period), start $(r grpo.val_at_start), end $(r grpo.val_at_end)) but data.validation is empty: NeMo-RL stops in setup unless the training dataset has its own validation split; set grpo.val_period=0"
fi
echo "  rewards: skip zero-advantage groups $(r grpo.skip_zero_advantage_groups), reward shaping $(r grpo.reward_shaping.enabled), truncated reward coefficient $(r grpo.reward_shaping.stop_properly_penalty_coef)"
[[ -n "$(r policy.megatron_cfg.env_vars.FI_CXI_REQ_BUF_SIZE)" ]] && echo "  trainer rx buffers: request $(r policy.megatron_cfg.env_vars.FI_CXI_REQ_BUF_SIZE), overflow $(r policy.megatron_cfg.env_vars.FI_CXI_OFLOW_BUF_SIZE) bytes"
echo "  loss: IS correction $(r loss_fn.use_importance_sampling_correction) ($(r loss_fn.truncated_importance_sampling_type) $(r loss_fn.truncated_importance_sampling_ratio)), KL $(r loss_fn.reference_policy_kl_penalty), clip $(r loss_fn.ratio_clip_min)/$(r loss_fn.ratio_clip_max), dual-clip $(r loss_fn.ratio_clip_c); advantage: normalized $(r grpo.normalize_rewards), leave-one-out $(r grpo.use_leave_one_out_baseline)"
echo "  checkpoints: enabled $(r checkpointing.enabled), every $(r checkpointing.save_period), keep $(r checkpointing.keep_top_k), save-and-stop by $(r checkpointing.checkpoint_must_save_by); job time ${JOB_TIME:-?}"
o() { r "policy.megatron_cfg.optimizer.$1"; }
opt=$(o optimizer)
if [[ "${megatron}" == true ]]; then
  echo "  optimizer: ${opt}, lr $(o lr)$([[ "${opt}" == md_decoupling ]] && echo ", matrix lr $(o matrix_lr), gains lr $(o gains_lr)"), min lr $(o min_lr), weight decay $(o weight_decay), betas $(o adam_beta1)/$(o adam_beta2), distributed $(o use_distributed_optimizer), layer-wise $(o use_layer_wise_distributed_optimizer), cpu offload $(o optimizer_cpu_offload) ($(o optimizer_offload_fraction)), offload for logprobs $(r policy.offload_optimizer_for_logprob)"
fi

isnum() { [[ "$1" =~ ^[0-9]+$ ]]; }
(( train_nodes > 0 )) || err "no trainer nodes left (${NODES} nodes, ${gen_nodes} for generation)"
if [[ "${megatron}" == true ]]; then
  tp=$(r policy.megatron_cfg.tensor_model_parallel_size); pp=$(r policy.megatron_cfg.pipeline_model_parallel_size)
  ep=$(r policy.megatron_cfg.expert_model_parallel_size); etp=$(r policy.megatron_cfg.expert_tensor_parallel_size)
  if isnum "${tp}" && isnum "${pp}" && isnum "${ep}" && isnum "${etp}"; then
    train_gpus=$(( train_nodes * 4 ))
    # One node with its GPUs split: the trainer has the GPUs vLLM leaves.
    [[ "${colocated}" == false && -z "${gen_nodes}" && "${NODES}" == 1 ]] \
      && train_gpus=$(( 4 - $(r policy.generation.colocated.resources.gpus_per_node) ))
    (( train_gpus % (tp * pp) == 0 )) || err "trainer TP${tp} PP${pp} does not divide ${train_gpus} GPUs"
    (( train_gpus % (etp * ep * pp) == 0 )) \
      || err "trainer EP${ep} (expert TP${etp}) PP${pp} does not divide ${train_gpus} GPUs"
  fi
  if [[ "${opt}" == md_decoupling ]]; then
    [[ "$(o use_distributed_optimizer)" == false ]] || err "md_decoupling needs use_distributed_optimizer: false (it shards state with use_layer_wise_distributed_optimizer)"
    [[ "$(o optimizer_cpu_offload)" == false ]] || err "md_decoupling has no CPU-offload path; set optimizer_cpu_offload: false"
    [[ "$(o use_precision_aware_optimizer)" == false ]] || err "use_precision_aware_optimizer is Adam-only; set it to false for md_decoupling"
    [[ "$(o use_layer_wise_distributed_optimizer)" == true ]] || warn "md_decoupling without use_layer_wise_distributed_optimizer keeps the full optimizer state on every rank"
  fi
  # OptimizerParamScheduler asserts min_lr <= lr and lr_warmup_init <= lr, even without warmup.
  lr=$(o lr); minlr=$(o min_lr); initlr=$(r policy.megatron_cfg.scheduler.lr_warmup_init)
  gt() { awk -v a="$1" -v b="$2" 'BEGIN { exit !(a + 0 > b + 0) }'; }
  gt "${minlr}" "${lr}" && err "min_lr ${minlr} is above lr ${lr}; Megatron's scheduler rejects it"
  gt "${initlr}" "${lr}" && err "lr_warmup_init ${initlr} is above lr ${lr}; Megatron's scheduler rejects it (even with lr_warmup_iters 0)"
  # UCCL's internode kernels (flex dispatcher, EP across nodes) take their chunk sizes from
  # UCCL_EP_{DISPATCH,COMBINE}_CONFIG = sms,nvl_send,nvl_recv,rdma_send,rdma_recv and assert
  # these rules for the number of nodes an EP group spans (ep/src/internode.cu, ep_config.hpp).
  if [[ "$(r policy.megatron_cfg.moe_token_dispatcher_type)" == flex ]] && isnum "${ep}" && (( ep > 4 )); then
    rr=$(( ep / 4 ))
    [[ " 2 3 4 8 16 " == *" ${rr} "* ]] || err "UCCL internode kernels exist for EP groups of 2, 3, 4, 8 or 16 nodes; EP${ep} spans ${rr}"
    declare -A sms=()
    for kind in DISPATCH COMBINE; do
      cfg=$(r "policy.megatron_cfg.env_vars.UCCL_EP_${kind}_CONFIG")
      [[ -n "${cfg}" ]] || { warn "UCCL_EP_${kind}_CONFIG unset: UCCL's built-in table assumes 8 GPUs per node, check it for EP${ep}"; continue; }
      IFS=, read -r s ns nr rs rv <<<"${cfg}"
      sms[${kind}]=$s
      rva=$(( (rv + rs - 1) / rs * rs ))
      (( s % 2 == 0 )) || err "UCCL ${kind} '${cfg}': SM count must be even"
      (( ns < nr )) || err "UCCL ${kind} '${cfg}': nvl_send must be below nvl_recv"
      (( rs < rva && rs <= rva / 2 )) || err "UCCL ${kind} '${cfg}': rdma_send must be at most half of rdma_recv"
      if [[ "${kind}" == COMBINE ]]; then
        (( nr % rr == 0 )) || err "UCCL COMBINE '${cfg}': nvl_recv must be a multiple of the ${rr} nodes"
        mx=$(( rs > ns ? rs : ns ))
        (( nr / rr > mx )) || err "UCCL COMBINE '${cfg}': nvl_recv/${rr} nodes = $(( nr / rr )) must exceed max(rdma_send, nvl_send) = ${mx}"
        fw=$(( 16 / rr > 1 ? 16 / rr : 1 ))
        (( rs >= fw )) || err "UCCL COMBINE '${cfg}': rdma_send must be at least ${fw} at ${rr} nodes"
      fi
    done
    [[ -n "${sms[DISPATCH]:-}" && -n "${sms[COMBINE]:-}" && "${sms[DISPATCH]}" != "${sms[COMBINE]}" ]] \
      && err "UCCL dispatch and combine configs must use the same SM count"
  fi
fi
if isnum "${prompts}" && isnum "${gens}" && isnum "${gbs}"; then
  (( prompts * gens % gbs == 0 )) || err "samples per step ($(( prompts * gens ))) not a multiple of the global batch (${gbs})"
fi
if [[ "${packing}" == true ]]; then
  for t in "${mb_tokens}" "${lp_tokens}"; do
    if isnum "$t" && isnum "${maxlen}"; then
      (( t >= maxlen )) || err "packing budget ${t} tokens < max_total_sequence_length ${maxlen}"
    else
      warn "packing budget '${t}' is not a number; check it resolves to >= ${maxlen}"
    fi
  done
fi
if [[ "${async}" == true ]]; then
  [[ "$(r loss_fn.use_importance_sampling_correction)" == true ]] || err "async GRPO needs loss_fn.use_importance_sampling_correction"
  if [[ "${backend}" == vllm ]]; then
    [[ "$(r policy.generation.vllm_cfg.async_engine)" == true ]] || err "async GRPO needs policy.generation.vllm_cfg.async_engine"
  fi
fi
# Single controller (SCRIPT=examples/run_grpo_single_controller.py, recipes/minichonk-single-controller.yaml): what its
# setup refuses at the pin (nemo_rl/algorithms/single_controller_utils/config.py and setup.py), checked before the
# job waits in the queue, and what our legacy-only patches would leave undone without an error.
if [[ "${SCRIPT:-}" == *run_grpo_single_controller.py ]]; then
  on() { [[ "$(r "$1")" == true ]]; }
  sc_age=$(r async_rl.sampler.max_lookahead_versions); [[ -n "${sc_age}" ]] || sc_age=$(r async_rl.sampler.max_staleness_versions)
  sc_buf=$(r async_rl.max_buffered_rollouts); sc_min=$(r async_rl.min_groups_for_streaming_train)
  echo "  single controller: sampler $(r async_rl.sampler.name) (lookahead ${sc_age:-?}), train on ${sc_min} groups, in flight $(r async_rl.max_inflight_prompts), buffered ${sc_buf}, data plane $(r data_plane.backend) (enabled $(r data_plane.enabled)), save data plane $(r checkpointing.save_data_plane)"
  on data_plane.enabled || err "single controller needs data_plane.enabled: true (TransferQueue)"
  a=$(r grpo.async_grpo); [[ -z "${a}" || "${a}" == null ]] || err "single controller reads async_rl; set grpo.async_grpo: null"
  # Validation runs grpo.validate between steps (NeMo-RL patch 0078); data.validation is checked above.
  # grpo.reward_shaping and grpo.reward_scaling run on the single controller at the pin (its advantage stage,
  # NVIDIA-NeMo/RL #4882). So does dynamic sampling: each slot of a step replaces a zero-variance group with a new prompt
  # (NeMo-RL checks the rest at setup: in_order or windowed sampler, no token capture,
  # grpo.dynamic_sampling_max_gen_batches). Under windowed (NeMo-RL patch 0084) no step is stamped, so there is no
  # per-step refill limit: grpo.dynamic_sampling_max_gen_batches must be null.
  # skip_zero_advantage_groups (patch 0074) drops those groups without refilling them; with both on it has nothing left
  # to drop.
  if on grpo.use_dynamic_sampling; then
    case "$(r async_rl.sampler.name)" in
      in_order) ;;
      windowed)
        g=$(r grpo.dynamic_sampling_max_gen_batches)
        [[ -z "${g}" || "${g}" == null ]] || err "single controller: grpo.use_dynamic_sampling with the windowed sampler needs grpo.dynamic_sampling_max_gen_batches: null (it is ${g})" ;;
      *) err "single controller: grpo.use_dynamic_sampling needs async_rl.sampler.name: in_order or windowed" ;;
    esac
    on grpo.skip_zero_advantage_groups && err "single controller: grpo.use_dynamic_sampling refills zero-variance groups; set grpo.skip_zero_advantage_groups: false"
  fi
  if [[ "${backend}" == vllm ]]; then
    [[ "${colocated}" == false ]] || err "single controller needs vLLM on its own GPUs (policy.generation.colocated.enabled: false)"
    on policy.generation.vllm_cfg.async_engine || err "single controller needs policy.generation.vllm_cfg.async_engine: true"
  fi
  if isnum "${prompts}" && isnum "${gens}" && isnum "${gbs}"; then
    (( prompts * gens == gbs )) || err "single controller trains one batch per step: policy.train_global_batch_size (${gbs}) must be ${prompts} x ${gens} = $(( prompts * gens ))"
  fi
  epochs=$(r grpo.max_num_epochs); isnum "${epochs}" && (( epochs > 0 )) || err "single controller needs a positive grpo.max_num_epochs (it is ${epochs})"
  on checkpointing.enabled && ! on checkpointing.save_data_plane && err "single controller with checkpoints needs checkpointing.save_data_plane: true"
  if isnum "${sc_age}"; then
    (( sc_age == 0 )) || on loss_fn.use_importance_sampling_correction || err "single controller with lookahead ${sc_age} needs loss_fn.use_importance_sampling_correction"
    # A gated sampler admits one batch per version ahead and needs room for all of them; windowed never gates, so the
    # buffer only has to hold the groups one step trains on (NeMo-RL's required_buffer_capacity).
    if [[ "$(r async_rl.sampler.name)" == windowed ]]; then
      isnum "${sc_buf}" && isnum "${sc_min}" && { (( sc_buf >= sc_min )) || err "async_rl.max_buffered_rollouts ${sc_buf} < min_groups_for_streaming_train ${sc_min}; no step could be assembled"; }
    elif isnum "${prompts}" && isnum "${sc_buf}"; then
      (( sc_buf >= prompts * (sc_age + 1) )) || err "async_rl.max_buffered_rollouts ${sc_buf} < ${prompts} prompts x (lookahead ${sc_age} + 1); the rollout pump would deadlock"
    fi
  fi
  isnum "${sc_min}" && isnum "${prompts}" && (( sc_min > prompts )) && err "async_rl.min_groups_for_streaming_train ${sc_min} > num_prompts_per_step ${prompts}"
  # Several dataloaders (patch 0073): each task's share of a step, adding up to num_prompts_per_step.
  if on data.use_multiple_dataloader; then
    shares=$(r data.num_prompts_per_dataloader)
    total=$(printf '%s\n' "${shares}" | sed -nE 's/^[^:#]+:[[:space:]]*([0-9]+)[[:space:]]*$/\1/p' | paste -sd+ - | bc 2>/dev/null)
    [[ "${total}" == "${prompts}" ]] || err "single controller with data.use_multiple_dataloader needs data.num_prompts_per_dataloader (${shares}) to add up to num_prompts_per_step ${prompts}"
  fi
  # grpo.skip_zero_advantage_groups (patch 0074): exact only when an equal-reward group has no gradient.
  if on grpo.skip_zero_advantage_groups; then
    est=$(r grpo.adv_estimator.name); [[ -z "${est}" || "${est}" == null || "${est}" == grpo ]] \
      || err "grpo.skip_zero_advantage_groups on the single controller needs grpo.adv_estimator.name grpo (it is ${est})"
    kl=$(r loss_fn.reference_policy_kl_penalty); [[ "${kl}" =~ ^0(\.0*)?$ ]] \
      || err "grpo.skip_zero_advantage_groups on the single controller needs loss_fn.reference_policy_kl_penalty 0 (it is ${kl})"
  fi
  # NeMo-RL patches that change grpo.py's loop, which the single controller does not run.
  [[ -n "$(r env.judge_pool)$(r env.extra_judge_pools)" ]] && warn "judge pools (patches 0019, 0027) are set up by grpo.py only; the single controller starts none"
fi
# vLLM block FP8 rollouts (precision: fp8). With Apertus 2 (the image's vLLM takes block FP8) the refit can
# map neither KDA's in_proj_qkvgfab (b_proj and f_a_proj share a 128-row scale block) nor full
# attention's q/k/v_proj onto FP8 parameters, and would load them wrong without an error.
vc() { r "policy.generation.vllm_cfg.$1"; }
if [[ "${backend}" == vllm && "$(vc precision)" == fp8 ]]; then
  echo "  fp8: weights fp8, kv cache $(vc kv_cache_dtype) (unit scales $(vc fp8_kv_unit_scales)), deep_gemm $(vc use_deep_gemm), bf16 layers matching: $(vc quantization_ignored_layer_kws | sed 's/^- //' | tr '\n' ' ')"
  model="$(r policy.model_name | sed "s|\${oc.env:SCRATCH}|${SCRATCH:-}|")"
  if grep -qs '"model_type": *"apertus2"' "${model}/config.json"; then
    vc quantization_ignored_layer_kws | grep -qx -- '- self_attn' \
      || err "FP8 with Apertus 2 needs quantization_ignored_layer_kws: [self_attn]; the refit would load its attention projections wrong"
    [[ "$(vc use_deep_gemm)" == true ]] \
      && err "use_deep_gemm forces DeepGEMM for the FP8 experts, which lacks Apertus 2's sssglu activation; leave it false"
  elif [[ ! -f "${model}/config.json" ]]; then
    warn "cannot read ${model}/config.json; the Apertus 2 FP8 checks were skipped"
  fi
  if [[ "$(vc kv_cache_dtype)" == fp8* && "$(vc fp8_kv_unit_scales)" != true ]]; then
    [[ "${async}" == true || "$(r policy.megatron_cfg.pipeline_model_parallel_size)" != 1 ]] \
      && err "FP8 KV scale calibration needs sync rollouts and trainer PP1; set fp8_kv_unit_scales: true"
  fi
fi
if [[ "${backend}" == megatron ]]; then
  [[ "${megatron}" == true ]] || err "megatron generation needs the Megatron trainer (policy.megatron_cfg.enabled)"
  if [[ "${colocated}" == false ]] && isnum "${gen_nodes}" && isnum "${gen_tp}" && isnum "${gen_pp}" && isnum "${gen_ep}"; then
    gen_gpus=$(( gen_nodes * 4 ))
    (( gen_gpus % (gen_tp * gen_pp) == 0 && (gen_gpus / (gen_tp * gen_pp)) % gen_ep == 0 )) \
      || err "generation EP${gen_ep} does not divide the data-parallel size of ${gen_gpus} GPUs at TP${gen_tp} PP${gen_pp}"
  fi
  [[ "${gen_deepep}" == true && "${gen_dispatcher}" != flex ]] && err "generation sets moe_enable_deepep with dispatcher ${gen_dispatcher}; Megatron requires flex for DeepEP"
  [[ "$(r loss_fn.use_importance_sampling_correction)" == true && "$(g logprobs_mode)" != raw_logprobs ]] \
    && warn "generation logprobs_mode $(g logprobs_mode): importance weights compare against the trainer's raw log-probs; raw_logprobs matches them"
  [[ "$(g kv_cache_management_mode)" == recompute ]] && [[ "$(r grpo.async_grpo.recompute_kv_cache_after_weight_updates)" != true ]] \
    && err "kv_cache_management_mode recompute needs grpo.async_grpo.recompute_kv_cache_after_weight_updates"
fi
# Refit chunking must agree on both sides of the weight broadcast. Megatron generation
# inherits the trainer's env_vars unless mcore_generation_config.env_vars replaces them.
for v in NRL_REFIT_BUFFER_MEMORY_RATIO NRL_REFIT_NUM_BUFFERS; do
  t=$(r "policy.megatron_cfg.env_vars.$v"); [[ "${megatron}" == true ]] || t=$(r "policy.automodel_cfg.env_vars.$v")
  if [[ "${backend}" == megatron ]]; then
    gv=$t; [[ -n "$(g env_vars)" ]] && gv=$(g "env_vars.$v")
  else
    gv=$(r "policy.generation.vllm_cfg.env_vars.$v")
  fi
  [[ "$t" == "$gv" ]] || err "$v differs between trainer ('$t') and generation ('$gv'); the refit broadcast hangs"
done
must=$(r checkpointing.checkpoint_must_save_by)
# A command-line value arrives quoted ('01:23:30:00'), as Hydra needs it.
must=${must//\'/}; must=${must//\"/}
if [[ "$(r checkpointing.enabled)" != false && -n "${must}" && "${must}" != null && -n "${JOB_TIME:-}" ]]; then
  secs() { local s=$1 d=0; [[ "$s" == *-* ]] && { d=${s%%-*}; s=${s#*-}; }; IFS=: read -r a b c <<<"$s"; echo $(( d*86400 + 10#$a*3600 + 10#$b*60 + 10#${c:-0} )); }
  IFS=: read -r md mh mm ms <<<"${must}"
  must_s=$(( 10#$md*86400 + 10#$mh*3600 + 10#$mm*60 + 10#$ms ))
  (( must_s < $(secs "${JOB_TIME}") )) || warn "checkpoint_must_save_by ${must} is not before the job time ${JOB_TIME}: the job is killed before it saves"
fi
# Files a run reads, with ${oc.env:VAR} as the job will see it (run.sh exports those variables): every data_path under
# `data`, and every system_prompt_file and prompt_file there (the thinking-level frames; a missing one fails the job
# at data loading). A path that is not absolute after that (a Hugging Face dataset name) is not checked.
# The job sees RL_INFRA_DIR (the frames are under it); here it is this checkout unless the caller set it.
: "${RL_INFRA_DIR:=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}"
check_files() {   # <yq path> <what>; counts into checked_files
  local line key path match name fallback value
  while IFS= read -r line; do
    key="${line%%: *}"; path="${line#*: }"
    [[ -z "${path}" || "${path}" == null ]] && continue
    # A reference to another key of the config (${frames.default}), followed up to five levels.
    local hops=0
    while [[ "${path}" =~ \$\{([A-Za-z_][A-Za-z0-9_.]*)\} ]] && (( hops < 5 )); do
      match="${BASH_REMATCH[0]}"; value="$(yq r "${merged}" "${BASH_REMATCH[1]}" 2>/dev/null)"
      [[ -n "${value}" && "${value}" != null ]] || break
      path="${path//"${match}"/"${value}"}"; hops=$((hops + 1))
    done
    while [[ "${path}" =~ \$\{oc\.env:([A-Za-z_][A-Za-z0-9_]*)(,([^}]*))?\} ]]; do
      match="${BASH_REMATCH[0]}"; name="${BASH_REMATCH[1]}"; fallback="${BASH_REMATCH[3]}"
      value="${!name:-${fallback}}"; path="${path//"${match}"/"${value}"}"
    done
    if [[ "${path}" == *'${'* ]]; then
      warn "${key} = ${path}: an interpolation this check cannot resolve, file not checked"
    elif [[ "${path}" == /* ]]; then
      checked_files=$((checked_files + 1))
      [[ -e "${path}" ]] || err "$2 missing: ${key} = ${path}"
    fi
  done < <(yq r "${merged}" --printMode pv "$1" 2>/dev/null)
}
checked_files=0; check_files 'data.**.data_path' "dataset file"; data_files=${checked_files}
checked_files=0; check_files 'data.**.system_prompt_file' "system prompt file"
check_files 'data.**.prompt_file' "prompt file"
echo "  datasets: ${data_files} files checked; prompt and frame files: ${checked_files} checked"
for k in "${new_keys[@]}"; do
  err "override ${k} sets a key the config does not have; NeMo-RL rejects that, add it as +${k}=..."
done
echo "== preflight: ${errors} error(s), ${warnings} warning(s)"
(( errors == 0 ))
