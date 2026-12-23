# Patches

Our changes to the repositories a run uses, applied by `../setup/setup.sh` on top of the commits in `../env/pin`.

| Folder | Repository | How |
|---|---|---|
| `nemo-rl-prs/` | NeMo-RL: the swiss-ai fork PRs the pin needs (#5, #1, #8, #9), ported to it, one patch per PR (see `../env/pin`) | `git am`, first |
| `ray-sub/` | NeMo-RL's `ray.sub`: Alps container engine, one srun step, memory binding, pyxis flags | `git am`, second |
| `nemo-rl/` | NeMo-RL (upstream at the pin) | `git am` in number order; an existing clone gets the patches whose subject it lacks |
| `megatron/` | Megatron-LM-MoE; 0007 is KCP context parallelism | `git apply` on the working tree |
| `gym/` | NeMo Gym, for Gym tasks (`../setup/setup-gym.sh`) | `git apply` on the working tree |
| `automodel/` | Automodel | `git apply` on the working tree |

A new NeMo-RL change: commit it in a clone of your own, then export it with the next free number and a subject no
other patch has (`setup.sh` matches patches by subject):

    git -C <clone> format-patch --start-number <next> -o backends/nemo-rl/patches/nemo-rl/ <base>..HEAD

A patch from `format-patch` keeps the commit's author, so an upstream PR made from it is attributed to whoever wrote
it. Some patches in the other folders are plain diffs without an author; new ones should be in git format.

The `nemo-rl/` series was rebased from the swiss-ai fork pin onto upstream NeMo-RL 4ffad65bf (see `../env/pin`); each
patch kept its number, subject and author. Numbers with no patch: 0032 (NVIDIA-NeMo/RL #3882), 0045 (vLLM 0.28 KV-cache
scales) and 0050 (`megatron_cfg.distributed_timeout_minutes`) are upstream. 0073 and 0074 were rewritten for the pin's
Single-Controller code (`rollout_checkpointing/`, `advantage_stage.py`); 0074 now also judges groups on the shaped
rewards. 0075 on the old pin backports NVIDIA-NeMo/RL #4882, which this pin has; 0076 is the first patch made at this pin
(vLLM preemptions), 0077 the Apertus 2 token mask for vLLM 0.31. 0078 validates on the single controller
(grpo.validate between steps, as the legacy loop). 0079 skips FP8 KV scales on linear-attention layers of hybrid
models during refit. 0080 sends training shards zero-copy through the Ray object store and skips bitwise-zero
logprob placeholders (prevents host-RAM OOMs at 131K). 0081 passes environment observation token_ids through native
multi-turn rollouts. 0082 adds env.train_off_head (keeps the trainer off the Ray head node and pins the first vLLM
node there). 0083 adds truncation-aware dynamic sampling (stop_properly_penalty_coef), unlimited refills
(grpo.dynamic_sampling_max_gen_batches: null), and per-group logging (<log_dir>/prompt_groups.jsonl). 0084 runs
dynamic sampling with the windowed sampler (evicts/aborts stale groups and logs events to
<log_dir>/prompt_group_events.jsonl). 0085 ages each prompt group from the weight version vLLM held at its first
generated token rather than dispatch time. 0086 adds an opt-in adaptive AIMD in-flight prompt controller
(async_rl.adaptive_inflight, disabled by default) driven by live vLLM KV usage, waiting queue, and preemptions.
The next free number is 0087.
