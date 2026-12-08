# IFGym FlashAttention failure diagnostics

This directory contains opt-in, isolated diagnostics for the 2026-11-14
Apertus 8B 32k failure. The probe changes no IFGym, NeMo-RL, Automodel, or
Transformers source. It must be enabled in each Ray worker's Python startup
environment; enabling it in the driver alone does not instrument remote
workers.

## Failure and data audit

Job 3937111 completed validation before its first optimizer backward failed.
The saved train rollout has 512 samples. Every sample has one response turn,
one turn reward, and one reward detail. The saved validation rollout has 20
completed one-turn samples with the same alignment. This provides no evidence
of a multi-turn truncation or reward alignment problem in this run. The saved
rollout JSONL does not contain token IDs or log probabilities, so it cannot
replay the exact optimizer batch.

The saved stack is `loss.backward()` in NeMo-RL Automodel training, followed by
`flash_attn_interface.py` varlen backward and `flash_attn_gpu.varlen_bwd`, which
reported an illegal CUDA memory access. The pinned Automodel code enables
FlashAttention 2 for sequence packing in
`nemo_rl/models/automodel/setup.py`; its
`nemo_automodel/components/models/common/packing.py` patch supplies packed
`cu_seqlens` via Transformers' `_get_unpad_data`. The prepared source checkout
does not include the launch image's installed Transformers or FlashAttention
Python package files. The exact installed package versions therefore must be
read from the diagnostic worker JSONL or the launch image itself.

The saved task configuration contains no `CUDA_LAUNCH_BLOCKING` or
`TORCH_SHOW_CPP_STACKTRACES` override, and the saved worker launcher does not
export them. Persisted artifacts cannot establish the effective environment
inside the old Ray workers.

## Worker probe

Add this directory to `PYTHONPATH` before Ray workers start and set
`IFGYM_FA_PROBE_LOG` to a shared writable path prefix, for example:

```bash
export PYTHONPATH="/path/to/if-gym/rl-infra/experts/instruction-following/scripts/diagnostics${PYTHONPATH:+:$PYTHONPATH}"
export IFGYM_FA_PROBE_LOG=/shared/run-dir/fa-varlen
```

At worker startup, `sitecustomize.py` sets `CUDA_LAUNCH_BLOCKING=1` and
`TORCH_SHOW_CPP_STACKTRACES=1`, then writes a `worker_start` event with package
versions. That event verifies that the diagnostic path reached each process.
It wraps
`flash_attn.flash_attn_interface._wrapped_flash_attn_varlen_backward` after the
module is imported, logs metadata before and after the call, and synchronizes
CUDA at the call boundary. On failure it logs the exception type and Python
stack frames without exception text. Each worker writes
`<prefix>.rank-<rank>.pid-<pid>.jsonl`.

The JSONL records package versions, effective debug environment flags, Q/K/V,
output and gradient tensor shapes, dtypes and strides, scalar kernel settings,
full Q/K `cu_seqlens`, total packed tokens, maximum observed sequence lengths,
and checks for monotonic cumulative lengths, zero start, and matching token
totals. A worker hook wraps NeMo-RL's `get_flash_attention_kwargs(input_lengths)`
and records each microbatch's true input lengths and expected cumulative
boundaries. The backward record compares the actual FA Q boundaries with those
expected lengths, which detects a collapsed or otherwise mismatched packed
mask. At the first backward event it also records loaded PyTorch/CUDA versions
and the active device name and compute capability. It records no tensor
contents, prompts, or exception messages. Reading
the worker log files verifies that the probe actually ran in Ray workers and
that both flags reached them.

Because device synchronization and copying cumulative lengths to CPU alter
timing, this probe is for reproducing/localizing the failure, not measuring
throughput. Use a separate diagnostic run and remove its `PYTHONPATH` and
environment variable afterward.

## CPU-only test

```bash
python -m unittest rl-infra/experts/instruction-following/scripts/diagnostics/test_sitecustomize.py -v
```
