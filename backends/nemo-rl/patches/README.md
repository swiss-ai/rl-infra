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
| `vllm/` | the vLLM Apertus 2 model file | `patch` on a copy of the file |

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
(vLLM preemptions). The next free number is 0077.
