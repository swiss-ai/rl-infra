#!/bin/bash
# RL training on rl-infra: one RL expert, or any task file (on any cluster with a sites/ profile):
#   bash run.sh <expert> [overrides...]           e.g.  bash run.sh stem     (experts/stem/base.yaml)
#   bash run.sh <task.yaml> [overrides...]        e.g.  bash run.sh experts/stem/dev/<variant>.yaml
# An expert's base.yaml says what to train on (datasets, environments, their shares of a step,
# validation) and, with the rl-infra keys below, which recipe, context and node tier its run uses.
# Under it run.sh puts experts/main.yaml, the run settings every expert shares (checkpoints, rollout
# dump, validation period, default tier and time); a task in the older layout (recipe in `defaults`,
# the files in archive/) does not take it and runs as it ran.
# Every launch first brings the setup up to date; the first one clones the sources and stages the
# model, later ones take seconds. Hydra overrides after the task file win over everything.
#
# Three ways to run it:
#   bash run.sh <task>             full run: submits the job, logs to W&B (refuses to start without it)
#   DEBUG=1 bash run.sh <task>     debug run: the name ends in -DEBUG, and unless the command line says
#                                  otherwise: 3 steps, no validation, no checkpoints, 2-hour limit
#   DRY_RUN=1 bash run.sh <task>   either of the two, shown instead of run: nodes, context, the overrides
#                                  made here, the config copies, preflight and the sbatch command; no
#                                  setup (it may change the NeMo-RL clone), no job
#
# Keys run.sh reads from the yaml files, not command-line arguments. They are written at the top level of
# experts/main.yaml, an expert's base.yaml or a dev file (a later file wins, as for any key) and are rl-infra's own:
# NeMo-RL does not know them, so run.sh turns them into NeMo-RL settings and leaves them out of the job's copies.
# Defaults: size, job_time and context in experts/main.yaml; recipe (and pydeps, script) in the expert's base.yaml.
# A recipe with `backend: megatron-sft` or `backend: nemo-rl-sft` is supervised fine-tuning: run.sh hands the task to that
# backend's SFT launcher (backends/megatron-sft/launch.sh, backends/nemo-rl/sft/launch.sh).
#   recipe:    model and algorithm, a file under recipes/ (path relative to this repository)
#   context:   longest prompt + answer in tokens (up to 131072); with the recipe's context_parallel block it sets
#              CP (context / tokens_per_gpu, rounded up to a power of 2), packing (= context), KCP above CP 4
#              and the memory fraction
#   size:      nodes: a tier of the recipe's base layout (`nodes:` in the recipe; Chonk 8 trainer x 8 vLLM):
#              lite (base trainer, half the vLLM; with a single vLLM node, one node with its GPUs split in half),
#              cheap (the base), expensive (twice the base), ultra (expensive with twice the vLLM); or explicit
#              counts, <trainer>+<vLLM> (e.g. 16+32); or one node with its GPUs split, <trainer GPUs>g+<vLLM GPUs>g
#              (e.g. 2g+2g); or a named size from recipes/sizes/<recipe>.yaml, with trainer settings of its own
#              (Chonk SFT v0.2: budget, 4 trainer + 2 vLLM nodes; budget-sync, 4 nodes with vLLM on the trainer
#              GPUs). All sizes: recipes/sizes/README.md
#   job_time:  Slurm time limit; a checkpointing run saves and stops 30 minutes before it
#   pydeps:    a list of extra Python packages for the job (pip requirement strings), installed in an overlay
#              of their own (backends/nemo-rl/job/pydeps.sh)
#   script:    entry point instead of examples/run_grpo.py (NeMo Gym tasks)
# A task without `recipe:` names its recipe in `defaults` (the older layout).
#
# Environment: RUN names the run (default: the task's path under experts/ and the time, e.g.
# stem-20261120-081500, stem-dev-<variant>-20261120-081500). RECIPE, SIZE and JOB_TIME replace the
# value of recipe, size and job_time from the yaml files for one launch (context has no such variable).
# W&B: WANDB_PROJECT, WANDB_ENTITY and WANDB_KEY_FILE in site.env. PARTITION, ACCOUNT as usual.
#
# The job reads a copy of every config file made at launch (${OUT}/configs/<run>-<time>/), so an edit
# made while it waits in the queue, runs or retries does not reach it.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 1; }
[[ $# -ge 1 ]] || usage
# An expert name or folder stands for that expert's base.yaml.
if [[ -f "$1" ]]; then TASK="$1"
elif [[ -d "$1" && -f "$1/base.yaml" ]]; then TASK="$1/base.yaml"
elif [[ -f "${ROOT}/experts/$1/base.yaml" ]]; then TASK="${ROOT}/experts/$1/base.yaml"
else echo "ERROR: $1 is neither a task file nor an expert ($(cd "${ROOT}/experts" && ls -d */ | tr -d / | tr '\n' ' '))" >&2; exit 1
fi
TASK="$(realpath "${TASK}")"; shift
if [[ "${TASK}" == "${ROOT}/experts/"* ]]; then
    expert="${TASK#"${ROOT}/experts/"}"
    export EXPERT_DIR="${ROOT}/experts/${expert%%/*}"
fi
# The run settings every expert shares; taken by tasks in the expert layout (with a `recipe:` key).
MAIN="${ROOT}/experts/main.yaml"
BACKEND_DIR="${ROOT}/backends/nemo-rl"
source "${ROOT}/sites/load.sh" && rl_infra_load
source "${ROOT}/backends/nemo-rl/config/config.sh"
TMP="$(mktemp -d)"; trap 'rm -rf "${TMP}"' EXIT
# The NeMo-RL clone may not exist yet (setup.sh below makes it); its files hold no rl-infra keys.
export CONFIG_SKIP_MISSING_NEMO_RL=1

# --- rl-infra keys of the task (with experts/main.yaml under it in the expert layout)
config_resolve "${TASK}" "${TMP}/task.yaml"
task_key() { local v; v="$(yq r "${TMP}/task.yaml" "$1")"; [[ "${v}" == null ]] && v=""; echo "${v}"; }
TASK_RECIPE="$(task_key recipe)"
# A supervised fine-tuning recipe goes to its launcher: `backend: megatron-sft` (Apertus SFT trainer, Apertus 2 models)
# to backends/megatron-sft/launch.sh, `backend: nemo-rl-sft` (NeMo-RL run_sft.py, HF models) to backends/nemo-rl/sft/launch.sh.
SFT_RECIPE="${RECIPE:-${TASK_RECIPE}}"; [[ -z "${SFT_RECIPE}" || "${SFT_RECIPE}" == /* ]] || SFT_RECIPE="${ROOT}/${SFT_RECIPE}"
if [[ -n "${SFT_RECIPE}" && -f "${SFT_RECIPE}" ]]; then
    case "$(yq r "${SFT_RECIPE}" backend)" in
        megatron-sft) exec bash "${ROOT}/backends/megatron-sft/launch.sh" "${TASK}" "$@" ;;
        nemo-rl-sft)  exec bash "${ROOT}/backends/nemo-rl/sft/launch.sh" "${TASK}" "$@" ;;
    esac
fi
if [[ -n "${TASK_RECIPE}" ]]; then
    printf 'defaults:\n  - %s\n  - %s\n' "${MAIN}" "${TASK}" > "${TMP}/with-main.yaml"
    config_resolve "${TMP}/with-main.yaml" "${TMP}/task.yaml"
fi
CONTEXT="$(task_key context)"
SIZE="${SIZE:-$(task_key size)}"
DEBUG="${DEBUG:-0}"; DRY_RUN="${DRY_RUN:-0}"
# A debug run gets 2 hours unless JOB_TIME is given; the task's job_time is for its full run.
if [[ "${DEBUG}" == 1 ]]; then JOB_TIME="${JOB_TIME:-02:00:00}"; else JOB_TIME="${JOB_TIME:-$(task_key job_time)}"; fi
TASK_SCRIPT="$(task_key script)"
if [[ -n "${TASK_SCRIPT}" && -f "${ROOT}/${TASK_SCRIPT}" ]]; then TASK_SCRIPT="${ROOT}/${TASK_SCRIPT}"; fi

# --- run name and W&B
if [[ -z "${RUN:-}" ]]; then
    # experts/stem/base.yaml -> stem-<time>, experts/stem/dev/mix-a.yaml -> stem-dev-mix-a-<time>
    if [[ "${TASK}" == "${ROOT}/experts/"* ]]; then name="${TASK#"${ROOT}"/experts/}"; else name="$(basename "${TASK}")"; fi
    name="${name%.yaml}"; name="${name%/base}"
    RUN="${name//\//-}-$(date +%Y%m%d-%H%M%S)"
fi
[[ "${DEBUG}" == 1 && "${RUN}" != *-DEBUG ]] && RUN="${RUN}-DEBUG"
if [[ -z "${WANDB_PROJECT:-}" ]]; then
    [[ "${DEBUG}" == 1 ]] || { echo "ERROR: a full run must log to W&B: set WANDB_PROJECT in site.env (or DEBUG=1 for a debug run)" >&2; exit 1; }
    echo "WARNING: WANDB_PROJECT is not set: this debug run logs to TensorBoard only" >&2
fi
export RUN

# --- config: frozen copies of the recipe and task chains, merged by NeMo-RL in the job
DIR="${OUT}/configs/${RUN}-$(date +%Y%m%d-%H%M%S)"
parents=()
# A task that names no recipe at all (no `recipe:`, no `defaults`) gets vLLM + AdamW on the pretraining checkpoint.
if [[ -z "${RECIPE:-}" && -z "${TASK_RECIPE}" && -z "$(yq r "${TASK}" defaults)" ]]; then
    RECIPE="${ROOT}/recipes/archive/apertus2-chonk-vllm-adamw.yaml"
fi
if [[ -n "${RECIPE:-}" || -n "${TASK_RECIPE}" ]]; then
    if [[ -n "${RECIPE:-}" ]]; then R="$(realpath "${RECIPE}")"; else R="${ROOT}/${TASK_RECIPE}"; fi
    [[ -f "${R}" ]] || { echo "ERROR: recipe ${R} not found" >&2; exit 1; }
    config_freeze "${R}" "${DIR}"; parents+=("${FROZEN}")
    # A named size (size: budget) from recipes/sizes/<recipe>.yaml, or from the file of the recipe it builds on: its
    # `config`, and above `long_context.above` tokens its `long_context.config`, go into files between the recipe and
    # the rest; `base` names a size applied first; `max_context` refuses a longer context (recipes/sizes/README.md).
    SIZES=""
    if [[ -n "${SIZE}" && ! "${SIZE}" =~ ^(lite|cheap|expensive|ultra|[0-9]+\+[0-9]+|[0-9]+g\+[0-9]+g)$ ]]; then
        r="${R}"
        while [[ -n "${r}" ]]; do
            f="${ROOT}/recipes/sizes/$(basename "${r}")"
            if [[ -f "${f}" && -n "$(yq r "${f}" "${SIZE}" 2>/dev/null)" ]]; then SIZES="${f}"; break; fi
            p="$(_config_defaults "${r}" | head -1)"
            if [[ -n "${p}" && "${p}" != /opt/nemo-rl/* ]]; then r="$(_config_parent "${r}" "${p}")"; else r=""; fi
        done
    fi
    if [[ -n "${SIZES}" ]]; then
        NAMED_SIZE="${SIZE}"; chain=(); l="${SIZE}"; max=""
        while [[ -n "${l}" && "${l}" != null ]]; do
            [[ -n "$(yq r "${SIZES}" "${l}")" ]] || { echo "ERROR: size ${SIZE}: its base ${l} is not in ${SIZES}" >&2; exit 1; }
            chain=("${l}" ${chain[@]+"${chain[@]}"})
            if [[ -z "${max}" ]]; then max="$(yq r "${SIZES}" "${l}.max_context")"; fi
            if [[ "${max}" == null ]]; then max=""; fi
            l="$(yq r "${SIZES}" "${l}.base")"
        done
        if [[ -n "${max}" && -n "${CONTEXT}" ]] && (( CONTEXT > max )); then
            echo "ERROR: size ${SIZE} takes a context of up to ${max} tokens, not ${CONTEXT} (${SIZES#"${ROOT}"/} says why); a size with more trainer nodes takes it, e.g. size cheap" >&2
            exit 1
        fi
        for l in "${chain[@]}"; do
            for part in config long_context.config; do
                f="${DIR}/size-${l}.yaml"
                if [[ "${part}" == long_context.config ]]; then
                    above="$(yq r "${SIZES}" "${l}.long_context.above")"
                    [[ "${above}" =~ ^[0-9]+$ && -n "${CONTEXT}" ]] && (( CONTEXT > above )) || continue
                    f="${DIR}/size-${l}-long-context.yaml"
                fi
                [[ -n "$(yq r "${SIZES}" "${l}.${part}")" ]] || continue
                { echo "# Size ${l} of ${SIZES} (${part}), made at launch."; printf 'defaults:\n  - %s\n' "${parents[0]}"
                  yq r "${SIZES}" "${l}.${part}"
                  [[ "${part}" == config ]] && echo "nodes: $(yq r -j "${SIZES}" "${l}.nodes")"; } > "${f}"
                parents[0]="${f}"
            done
        done
    fi
    if [[ -n "${TASK_RECIPE}" ]]; then
        # Expert layout: recipe, then the shared run settings, then the expert's files. NeMo-RL applies a file's
        # `_override_: true` only against that file's own `defaults` chain (and OmegaConf refuses to merge a list
        # into a dict), so the recipe and main.yaml become parents of the task chain instead of siblings in
        # config.yaml: they go into the `defaults` of its first file without parents (e.g. shared/judges/
        # llm-judge.yaml under stem/base.yaml), and base.yaml's `data: {_override_: true}` replaces the recipe's.
        config_freeze "${MAIN}" "${DIR}"; MAIN_FROZEN="${FROZEN}"
        config_freeze "${TASK}" "${DIR}"
        leaf="${FROZEN}"
        while first="$(_config_defaults "${leaf}" | head -1)"; [[ -n "${first}" ]]; do leaf="$(_config_parent "${leaf}" "${first}")"; done
        { printf 'defaults:\n  - %s\n  - %s\n' "${parents[0]}" "${MAIN_FROZEN}"; cat "${leaf}"; } > "${leaf}.tmp"
        mv "${leaf}.tmp" "${leaf}"
        parents=()
    else
        # Older layout: the task names its recipe in `defaults`, which RECIPE replaces.
        config_freeze "${TASK}" "${DIR}" nodefaults
    fi
else
    R="(the task's defaults)"
    config_freeze "${TASK}" "${DIR}"
fi
parents+=("${FROZEN}")
CFG="${DIR}/config.yaml"
{ echo "defaults:"; printf '  - %s\n' "${parents[@]}"; } > "${CFG}"
config_resolve "${CFG}" "${TMP}/merged.yaml"
cfg() { local v; v="$(yq r "${TMP}/merged.yaml" "$1")"; [[ "${v}" == null ]] && v=""; echo "${v}"; }
OVR=()   # overrides made here; the command line's come after them and win

# --- nodes: a tier of the recipe's base layout (nodes: in the recipe), explicit counts, or the task's own
# Judge servers: env.judge_pool (server "judge") and env.extra_judge_pools.<model> (server "judge_<model>", one file
# per model in shared/judges/servers/). A server file lays out one vLLM replica (vllm_cfg TP x PP GPUs); the expert
# gives the server's nodes, which must hold whole replicas. They come on top of the tier's nodes.
JUDGE=0; SERVERS=()
pools=(); [[ -n "$(yq r "${TMP}/merged.yaml" env.judge_pool 2>/dev/null)" ]] && pools+=("judge_pool=judge")
for k in $(yq r "${TMP}/merged.yaml" --printMode p 'env.extra_judge_pools.*' 2>/dev/null); do
    k="${k#env.extra_judge_pools.}"; pools+=("extra_judge_pools.${k}=judge_${k}")
done
for p in "${pools[@]+"${pools[@]}"}"; do
    key="env.${p%%=*}"; name="${p#*=}"; n="$(cfg "${key}.num_nodes")"
    [[ "${n}" =~ ^[0-9]+$ ]] || { echo "ERROR: judge server ${name} has no node count: set ${key}.num_nodes in the expert's base.yaml" >&2; exit 1; }
    g=$(( $(cfg "${key}.generation.vllm_cfg.tensor_parallel_size" || true) + 0 )); (( g > 0 )) || g=1
    pp=$(( $(cfg "${key}.generation.vllm_cfg.pipeline_parallel_size" || true) + 0 )); (( pp > 0 )) && g=$(( g * pp ))
    (( n * GPUS_PER_NODE >= g && n * GPUS_PER_NODE % g == 0 )) \
        || { echo "ERROR: judge server ${name}: ${n} node(s) do not hold whole replicas of ${g} GPUs" >&2; exit 1; }
    JUDGE=$(( JUDGE + n )); SERVERS+=("${name}")
done
if [[ -n "$(yq r "${TMP}/merged.yaml" env.llm_judge 2>/dev/null)" ]]; then
    want="$(cfg env.llm_judge.judge_pool)"
    [[ " ${SERVERS[*]-} " == *" ${want} "* ]] \
        || { echo "ERROR: env.llm_judge.judge_pool is '${want}', not one of the run's judge servers (${SERVERS[*]-none})" >&2; exit 1; }
fi
TRAIN_GPUS=""; GEN_GPUS=""
if [[ -n "${SIZE}" ]]; then
    if [[ -z "${NAMED_SIZE:-}" && ! "${SIZE}" =~ ^(lite|cheap|expensive|ultra|[0-9]+\+[0-9]+|[0-9]+g\+[0-9]+g)$ ]]; then
        with=""
        for f in "${ROOT}"/recipes/sizes/*.yaml; do [[ -n "$(yq r "${f}" "${SIZE}" 2>/dev/null)" ]] && with+=" recipes/${f##*/}"; done
        if [[ -n "${with}" ]]; then
            echo "ERROR: size ${SIZE} is not implemented for ${R#"${ROOT}"/} (recipes/sizes/ defines it for:${with})" >&2
        else
            echo "ERROR: size ${SIZE}: a tier (lite, cheap, expensive, ultra), a named size (recipes/sizes/README.md), <trainer>+<vLLM> nodes (e.g. 16+32) or <n>g+<m>g" >&2
        fi
        exit 1
    fi
    # lite on a base layout with a single vLLM node (MiniChonk 1 x 1): half of it is less than a node, so lite is one
    # node with its GPUs split in half.
    LAYOUT="${SIZE}"; BI="$(cfg nodes.inference)"
    if [[ "${SIZE}" == lite && "${BI}" =~ ^[0-9]+$ ]] && (( BI < 2 )); then
        LAYOUT="$(( GPUS_PER_NODE / 2 ))g+$(( GPUS_PER_NODE / 2 ))g"
    fi
    if [[ -n "${NAMED_SIZE:-}" ]]; then
        TRAIN="$(yq r "${SIZES}" "${SIZE}.nodes.trainer")"; GEN="$(yq r "${SIZES}" "${SIZE}.nodes.inference")"
        [[ "${TRAIN}" =~ ^[0-9]+$ && "${GEN}" =~ ^[0-9]+$ ]] \
            || { echo "ERROR: size ${SIZE} in ${SIZES} needs nodes: {trainer: <n>, inference: <n>}" >&2; exit 1; }
    elif [[ "${LAYOUT}" =~ ^([0-9]+)g\+([0-9]+)g$ ]]; then
        # One node, its GPUs split between the trainer and vLLM (NeMo-RL's single-node layout for inference that is
        # not colocated: both run at the same time, so async GRPO works), e.g. 2g+2g.
        TRAIN_GPUS="${BASH_REMATCH[1]}"; GEN_GPUS="${BASH_REMATCH[2]}"
        (( TRAIN_GPUS > 0 && GEN_GPUS > 0 && TRAIN_GPUS + GEN_GPUS == GPUS_PER_NODE )) \
            || { echo "ERROR: size ${SIZE}: trainer and vLLM GPUs must be at least 1 each and add up to the node's ${GPUS_PER_NODE}" >&2; exit 1; }
        (( JUDGE == 0 )) || { echo "ERROR: size ${SIZE} is one node; judge servers need nodes of their own" >&2; exit 1; }
        TRAIN=1; GEN=0
        # The trainer's experts go over its own GPUs at most (a recipe's EP is set for whole nodes).
        EP="$(cfg policy.megatron_cfg.expert_model_parallel_size)"
        if [[ "${EP}" =~ ^[0-9]+$ ]] && (( EP > TRAIN_GPUS )); then
            OVR+=(policy.megatron_cfg.expert_model_parallel_size="${TRAIN_GPUS}")
        fi
    elif [[ "${LAYOUT}" =~ ^([0-9]+)\+([0-9]+)$ ]]; then
        TRAIN="${BASH_REMATCH[1]}"; GEN="${BASH_REMATCH[2]}"
    else
        BT="$(cfg nodes.trainer)"; BI="$(cfg nodes.inference)"
        [[ -n "${BT}" && -n "${BI}" ]] || { echo "ERROR: size ${SIZE} needs the recipe's base layout (nodes: trainer, inference); give the counts as SIZE=<trainer>+<vLLM> instead" >&2; exit 1; }
        # The tiers, from the recipe's base layout (trainer x inference nodes; Chonk 8 x 8):
        #   lite = base trainer, half the inference; cheap = base; expensive = twice the base;
        #   ultra = expensive with twice the inference.
        case "${SIZE}" in
            lite)      TRAIN="${BT}";         GEN=$(( BI / 2 )) ;;
            cheap)     TRAIN="${BT}";         GEN="${BI}" ;;
            expensive) TRAIN=$(( 2 * BT ));   GEN=$(( 2 * BI )) ;;
            ultra)     TRAIN=$(( 2 * BT ));   GEN=$(( 4 * BI )) ;;
            *) echo "ERROR: size ${SIZE}: a tier (lite, cheap, expensive, ultra), a named size (recipes/sizes/README.md), <trainer>+<vLLM> nodes (e.g. 16+32) or <n>g+<m>g" >&2; exit 1 ;;
        esac
    fi
    NODES=$(( TRAIN + GEN + JUDGE ))
    COLOCATED="$(cfg policy.generation.colocated.enabled)"
    if [[ -n "${TRAIN_GPUS}" ]]; then
        # A colocated size (vLLM on the trainer GPUs, e.g. budget-sync) shares every GPU.
        [[ "${COLOCATED}" == true ]] \
            && { echo "ERROR: size ${SIZE}: the recipe runs vLLM on the trainer GPUs (colocated); one node with its GPUs split needs a recipe that is not" >&2; exit 1; }
        OVR+=(cluster.num_nodes=1 policy.generation.colocated.resources.num_nodes=null
              policy.generation.colocated.resources.gpus_per_node="${GEN_GPUS}")
    else
        OVR+=(cluster.num_nodes="${NODES}")
        # A colocated recipe has no vLLM nodes of its own.
        if [[ "${COLOCATED}" == true ]]; then
            (( GEN == 0 )) || { echo "ERROR: size ${SIZE}: the recipe runs vLLM on the trainer nodes (colocated); give 0 vLLM nodes, e.g. ${TRAIN}+0" >&2; exit 1; }
        else
            OVR+=(policy.generation.colocated.resources.num_nodes="${GEN}")
        fi
    fi
else
    NODES="$(cfg cluster.num_nodes)"
    GEN=0; [[ "$(cfg policy.generation.colocated.enabled)" == false ]] && GEN="$(cfg policy.generation.colocated.resources.num_nodes)"
    TRAIN=$(( NODES - GEN - JUDGE ))
fi

# --- context: CP, packing and memory from the recipe's context_parallel block
#   tokens_per_gpu   most tokens of a packed micro-batch one trainer GPU holds: CP is context / tokens_per_gpu,
#                    rounded up to a power of 2 (Chonk 8192: 16K -> CP 2, 32K -> CP 4, 128K -> CP 16)
#   memory_fraction  NRL_CUDA_MEMORY_FRACTION, PyTorch's share of a trainer GPU (the rest: NCCL, Triton, CUDA);
#                    not set when the recipe leaves it out
# Packing budget = context. Above CP 4 the KDA layers need KCP: the pinned Megatron splits their 28 heads over at
# most 4 CP ranks. KCP is Megatron patch 0007 (backends/nemo-rl/patches/megatron/), chosen by
# linear_attention_cp_impl=kcp, and needs flash-linear-attention 0.5.2 (fla.ops.cp) in the overlay.
if [[ -n "${CONTEXT}" && "$(cfg context_parallel.preserve_recipe)" == true ]]; then
    CP="$(cfg policy.megatron_cfg.context_parallel_size)"; CP="${CP:-1}"
    PACK="$(cfg policy.sequence_packing.train_mb_tokens)"; MEMFRAC=""
    OVR+=(policy.max_total_sequence_length="${CONTEXT}")
elif [[ -n "${CONTEXT}" ]]; then
    (( CONTEXT <= 131072 )) || { echo "ERROR: context ${CONTEXT} is above 131072" >&2; exit 1; }
    TPG="$(cfg context_parallel.tokens_per_gpu)"
    [[ -n "${TPG}" ]] || { echo "ERROR: context: needs context_parallel.tokens_per_gpu in the recipe" >&2; exit 1; }
    CP=1; while (( CP * TPG < CONTEXT )); do CP=$(( CP * 2 )); done
    PACK="${CONTEXT}"; MEMFRAC="$(cfg context_parallel.memory_fraction)"
    PP="$(cfg policy.megatron_cfg.pipeline_model_parallel_size)"; RANKS=$(( ${TRAIN_GPUS:-$(( TRAIN * GPUS_PER_NODE ))} / ${PP:-1} ))
    (( RANKS % CP == 0 )) || { echo "ERROR: CP ${CP} (context ${CONTEXT}) does not divide the ${RANKS} trainer ranks of a pipeline stage" >&2; exit 1; }
    # Every packed sequence is padded to a multiple of 2 x CP, times TP with sequence parallelism (NeMo-RL's check).
    PAD=$(( CP > 1 ? 2 * CP : 2 )); TP="$(cfg policy.megatron_cfg.tensor_model_parallel_size)"
    [[ "$(cfg policy.megatron_cfg.sequence_parallel)" == true && "${TP:-1}" -gt 1 ]] && PAD=$(( PAD * TP ))
    OVR+=(policy.max_total_sequence_length="${CONTEXT}" policy.generation.max_new_tokens="${CONTEXT}"
          policy.sequence_packing.train_mb_tokens="${PACK}" policy.sequence_packing.logprob_mb_tokens="${PACK}"
          policy.megatron_cfg.context_parallel_size="${CP}" policy.make_sequence_length_divisible_by="${PAD}"
          # vLLM refuses a limit above the export's max_position_embeddings (16,384 for the SFT checkpoints)
          # unless this is set; the model has no position table, so the value is only that check.
          "++policy.generation.vllm_cfg.env_vars.VLLM_ALLOW_LONG_MAX_MODEL_LEN=\"'1'\"")
    [[ -z "${MEMFRAC}" ]] || OVR+=("++policy.megatron_cfg.env_vars.NRL_CUDA_MEMORY_FRACTION=\"'${MEMFRAC}'\"")
    if (( CP > 4 )); then
        KCP_PKGS=(flash-linear-attention==0.5.2 fla-core==0.5.2)
        OVR+=(++policy.megatron_cfg.model_overrides.linear_attention_cp_impl=kcp)
    fi
fi

# Expose the effective limit to expert container adapters before Ray workers start.
NEMO_RL_MAX_TOTAL_SEQUENCE_LENGTH="$(cfg policy.max_total_sequence_length)"
for override in "${OVR[@]}" "$@"; do
    setting="${override#+}"; setting="${setting#+}"
    if [[ "${setting}" == policy.max_total_sequence_length=* ]]; then
        NEMO_RL_MAX_TOTAL_SEQUENCE_LENGTH="${setting#*=}"
    fi
done
[[ "${NEMO_RL_MAX_TOTAL_SEQUENCE_LENGTH}" =~ ^[1-9][0-9]*$ ]] || {
    echo "ERROR: policy.max_total_sequence_length must resolve to a positive integer" >&2; exit 1;
}
export NEMO_RL_MAX_TOTAL_SEQUENCE_LENGTH

# --- debug run: short and without validation or checkpoints, unless the command line says otherwise
if [[ "${DEBUG}" == 1 ]]; then
    OVR+=(grpo.max_num_steps=3 grpo.val_at_start=false grpo.val_at_end=false grpo.val_period=1000
          checkpointing.enabled=false)
fi

# --- time limit, and the checkpoint deadline before it
JOB_TIME="${JOB_TIME:-05:00:00}"
if [[ "$(cfg checkpointing.enabled)" == true ]]; then
    t="${JOB_TIME}"; d=0; [[ "${t}" == *-* ]] && { d=${t%%-*}; t=${t#*-}; }
    IFS=: read -r h m s <<< "${t}"
    left=$(( d * 86400 + 10#${h} * 3600 + 10#${m} * 60 + 10#${s:-0} - 1800 ))
    (( left > 0 )) || { echo "ERROR: JOB_TIME ${JOB_TIME} leaves no time to save a checkpoint" >&2; exit 1; }
    # Quoted for Hydra, which reads an unquoted colon as a separator.
    OVR+=("checkpointing.checkpoint_must_save_by=\"'$(printf '%02d:%02d:%02d:%02d' $(( left / 86400 )) $(( left % 86400 / 3600 )) $(( left % 3600 / 60 )) $(( left % 60 )))'\"")
fi
export ACCOUNT PARTITION="${PARTITION:-${RUN_PARTITION:-${DEFAULT_PARTITION}}}" JOB_TIME SCRATCH
# HOME inside the container is not yours; task files find your files under ${oc.env:RL_USER_HOME} and the
# prepared datasets under ${oc.env:RL_DATA_DIR} (sites/<SITE>.env).
export RL_USER_HOME="${HOME}" RL_DATA_DIR="${RL_DATA_DIR:-}"
if [[ -z "${RL_DATA_DIR}" ]] && grep -q 'RL_DATA_DIR' "${DIR}"/*.yaml; then
    echo "ERROR: the task reads \${oc.env:RL_DATA_DIR}; set RL_DATA_DIR (sites/<SITE>.env or site.env)" >&2; exit 1
fi
mkdir -p "${OUT}/configs"

# --- runtime overlays (pydeps.sh)
# The extra Python packages of a job: the task's `pydeps:` list, flash-linear-attention for KCP, what NeMo Gym needs for a task with `script:`
# (PYDEPS_GYM_PKGS, backends/nemo-rl/env/stack.env) and apertus-common for the Apertus 2 message format. Each package list gets a
# directory of its own, named after it: overlays live on scratch, shared by all of your jobs, and pydeps.sh
# replaces one whose list changed, so a job never sees packages it did not ask for or an overlay another
# launch is rebuilding.
mapfile -t PKGS < <(yq r "${TMP}/task.yaml" 'pydeps[*]' 2>/dev/null | sed '/^null$/d;/^$/d')
PKGS+=(${KCP_PKGS[@]+"${KCP_PKGS[@]}"})
if [[ -n "${TASK_SCRIPT}" ]]; then
    PKGS+=("${PYDEPS_GYM_PKGS[@]}")
    export SCRIPT="${TASK_SCRIPT}"
    # Gym builds its server venvs with uv and keeps uv's cache (about 70k files per build) in the
    # directory NeMo-RL gives it: the container's `uv cache dir`, unless the config names one. NeMo-RL's
    # ray.sub unsets UV_CACHE_DIR before srun, so under pyxis (HANGANG) the container spec's value never
    # arrives and the cache fell back to $XDG_CACHE_HOME/uv on scratch, whatever JOB_UV_CACHE_DIR said.
    # Naming it in the config works on every site; it goes first, so a command-line override still wins.
    OVR=("++env.nemo_gym.uv_cache_dir=${JOB_UV_CACHE_DIR:-${SCRATCH}/.cache/uv}" "${OVR[@]}")
fi
PYDEPS_PKGS="$(IFS='|'; echo "${PKGS[*]}")" PYDEPS_PKGS_PY313=""
# The Apertus 2 message format (policy.generation.output_format: apertus2) encodes prompts and parses the
# frames with apertus-common, from the checkout setup.sh makes at the pin's commit.
unset PYDEPS_APERTUS2
if [[ "$(cfg policy.generation.output_format)" == apertus2 ]]; then
    source "${PIN_FILE}"
    export PYDEPS_APERTUS2="${SCRATCH}/nemo-rl-apertus2/apertus-common-${APERTUS_COMMON_COMMIT:0:9}"
    PYDEPS_PKGS_PY313="${PYDEPS_APERTUS2}"
fi
if [[ -n "${PYDEPS_PKGS}${PYDEPS_PKGS_PY313}" ]]; then
    PYDEPS="${SCRATCH}/nemo-rl-apertus2/pydeps-$(printf '%s %s' "${PYDEPS_PKGS}" "${PYDEPS_PKGS_PY313}" | sha1sum | cut -c1-10)"
fi
[[ -z "${PYDEPS_OVERRIDE:-}" ]] || PYDEPS="${PYDEPS_OVERRIDE}"
export PYDEPS PYDEPS_PKGS PYDEPS_PKGS_PY313

# A recipe on an SFT checkpoint names its export (absolute, or relative to $SCRATCH; a symlink to an
# export elsewhere works). The export
# is staged as $SCRATCH/models/<name>: its shards are linked, not copied; only the small files are copied
# when the modeling code has to be added to them. policy.model_name is set to that path here, so a recipe
# names the model once.
SFT_EXPORT="$(cfg sft_export)"
if [[ -n "${SFT_EXPORT}" ]]; then
    source "${PIN_FILE}"
    if [[ "${SFT_EXPORT}" == /* ]]; then SRC="${SFT_EXPORT}"; else SRC="${SCRATCH}/${SFT_EXPORT}"; fi
    export SRC DST="${SCRATCH}/models/$(basename "${SFT_EXPORT}")"
    OVR+=(policy.model_name="${DST}")
    # An export that already carries the modeling code (MODELING_SOURCE) is linked whole and only read;
    # stage_model.sh checks its hfconverter commit and auto_map.
    if [[ -f "${SRC}/MODELING_SOURCE" ]]; then
        export CHONK_MODEL_STAGE=link
    else
        export CHONK_MODEL_STAGE=copy STAGE_SHARDS=link
    fi
fi

echo "Task:    ${TASK}"
echo "Recipe:  ${R}"
if [[ -n "${TRAIN_GPUS}" ]]; then
    echo "Nodes:   1 = ${TRAIN_GPUS} trainer GPUs + ${GEN_GPUS} vLLM GPUs (size ${SIZE})"
else
    kind=tier; [[ -n "${NAMED_SIZE:-}" ]] && kind=size
    echo "Nodes:   ${NODES} = ${TRAIN} trainer + ${GEN} vLLM + ${JUDGE} judge${SIZE:+ (${kind} ${SIZE})}"
fi
[[ -n "${CONTEXT}" ]] && echo "Context: ${CONTEXT} tokens: CP ${CP} ($( (( CP > 4 )) && echo kcp || echo head)), packing ${PACK}, memory fraction ${MEMFRAC:-not set}"
echo "Run:     ${RUN} ($([[ "${DEBUG}" == 1 ]] && echo debug || echo full) run, time limit ${JOB_TIME})"
echo "Config:  ${CFG}"
echo "Overrides made here (the command line's come after them and win):"
printf '  %s\n' "${OVR[@]}"

# --- dry run: preflight and the sbatch command, without setup (which may change the NeMo-RL clone)
if [[ "${DRY_RUN}" == 1 ]]; then
    [[ -e "${NEMO_RL_DIR}/.git" ]] || {
        echo "ERROR: no NeMo-RL clone at ${NEMO_RL_DIR} yet: launch once without DRY_RUN, or run backends/nemo-rl/setup/setup.sh" >&2; exit 1; }
    exec bash "${BACKEND_DIR}/launch.sh" "${CFG}" "${NODES}" "${RUN}" "${OVR[@]}" "$@"
fi

LOG="${OUT}/setup.log"
echo "== setup (log: ${LOG})"
if [[ -n "${RUNTIME_CHECK_SCRIPT:-}" ]]; then
    bash "${RUNTIME_CHECK_SCRIPT}" > "$LOG" 2>&1 || {
        cat "$LOG"; echo "ERROR: runtime validation failed; no training submitted" >&2; exit 1;
    }
else
{ SKIP_VLLM_IMAGE=1 bash "${BACKEND_DIR}/setup/setup.sh" && { [[ "${SKIP_MODEL_STAGE:-0}" == 1 ]] || bash "${ROOT}/backends/nemo-rl/setup/stage_model.sh"; } \
    && { [[ -z "${TASK_SCRIPT}" ]] || bash "${BACKEND_DIR}/setup/setup-gym.sh"; }; } \
    > "${LOG}" 2>&1 || { tail -n 20 "${LOG}"; echo "ERROR: setup failed, see ${LOG}" >&2; exit 1; }
fi
cp "${LOG}" "${DIR}/setup.log"

submitted="$(bash "${BACKEND_DIR}/launch.sh" "${CFG}" "${NODES}" "${RUN}" "${OVR[@]}" "$@" | tee /dev/stderr | grep -oE 'Submitted batch job [0-9]+')"
jobid="${submitted##* }"
echo
echo "Run ${RUN} is job ${jobid}."
echo "  training log:   ${OUT}/slurm/${jobid}-logs/ray-driver.log"
echo "  config copies:  ${DIR}"
echo "  metrics:        ${OUT}/logs/${RUN}"
echo "  checkpoints:    ${OUT}/results/${RUN}"
