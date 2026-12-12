# Knowledge expert: its files, the store and how a run is put together

The knowledge expert (swiss-ai #1011: factuality, calibration, QA) trains Chonk with GRPO on questions graded by the
factuality grader, a NeMo Gym server (Gym patch 0100) asking the Qwen3.8-27B judge. Candidates, probes and selection
are built in `swiss-ai/factuality-sft-data` (`src/rl/`); this folder holds what a run needs from them.

| File | What it does |
|---|---|
| `base.yaml` | The official run (run 4): Chonk SFT v0.3, 128K on 8 + 8 + 2 judge nodes, grader v2.6, 100 steps with a checkpoint and validation every 10, the mix `mixes/run4/v1` |
| `dev/port-16k-budget.yaml` | Port check: run 3's mix at 16K on the budget size (below) |
| `dev/long-128k.yaml` | Long-context smoke: long MuSiQue up to 122,880 prompt tokens at 128K (below) |
| `scripts/mix_task.py` | Checks a mix folder in the store and writes its `task.yaml` (rows, shares of a step, system frame) |
| `scripts/stage_judge.sh` | Copies the judge (Qwen3.8-27B @ 1d4bf0f, bf16) into the store, once per cluster |

## The store

`/capstor/store/cscs/swissai/infra01/datasets/factuality-expert/rl/` (`$E/rl` below):

| Folder | Holds |
|---|---|
| `pool_v2/` | Pool v2: closed-book and grounded candidates (runs 2 and 3) |
| `candidates/<source>/v<n>/` | A source's RL candidates (`*.rl.jsonl`) and held-out set (`*.heldout.jsonl`) with their manifests: `pool_v3`, `long_musique`, `mintaka_ml` |
| `mixes/<mix>/v<n>/` | What a run trains on: `tasks.json`, `train/<task>.jsonl`, `validation/<task>.jsonl`, `system_frame.json`, `task.yaml` |
| `runs/<RUN>/` | A run's rollouts and the grader's per-window rates (`factuality_stats.jsonl`) |
| `SHA256SUMS` | Checksums of every candidate and mix file |

The judge lives at `$E/../models/Qwen3.8-27B-1d4bf0f` (`stage_judge.sh`).

## A run, step by step

1. **Candidates**: built and checked in factuality-sft-data, split with `src.rl.holdout`, copied to `candidates/`.
2. **Probe**: the SFT checkpoint answers each candidate k times (factuality-sft-data's eval harness, pool mode).
3. **Selection**: `src.rl.prompt_set` per task (pass-rate bands, abstain-optimal share), then `src.rl.tasks` writes
   the mix folder into `mixes/<mix>/v<n>/`.
4. **task.yaml**: `python3 experts/knowledge/scripts/mix_task.py $E/rl/mixes/<mix>/v<n>`.
5. **Run**: `base.yaml` (or a dev file) names the mix's `task.yaml` in `defaults`;
   `DRY_RUN=1 bash run.sh knowledge` first, then the run (Clariden: `PARTITION=highprio SBATCH_EXTRA=--qos=highprio2`).

## The smokes of the port (December 2026)

Run 3 trained on the factuality fork of rl-infra (`16c81fe`); these check the same reward and rows here.

- `dev/port-16k-budget.yaml`: run 3's mix (`mixes/run3/v1`) at 16K on the budget size; its first windows must match
  run 3's smoke `fc-smoke-v03-2`.
- `dev/long-128k.yaml`: a smoke mix with long MuSiQue rows of every length up to 122,880 prompt tokens, at 128K on
  8 + 8 + 2 nodes. The smoke mix: unprobed rows (`src.rl.rows`, a random sample) next to run 3's closed-book task,
  from a factuality-sft-data worktree with its client venv (`$PY`):

```bash
E=/capstor/store/cscs/swissai/infra01/datasets/factuality-expert; C=$E/rl/candidates/long_musique/v1
S=$SCRATCH/factuality_rl/smoke-long
$PY -m src.rl.rows --pool $C/musique_long_rl.checked.rl.jsonl --out-dir $S/multihop --n 192 --validation 8 \
    --seed 20261209 --render-style apertus2 --thinking high
$PY -m src.rl.rows --pool $C/musique_hop_long_rl.checked.rl.jsonl --out-dir $S/hops --n 96 --validation 8 \
    --seed 20261209 --render-style apertus2 --thinking low
# closed_book: run 3's selected closed-book prompt set (src.rl.prompt_set output, its selection folder)
$PY -m src.rl.tasks $E/rl/mixes/smoke-long/v1 --task closed_book=$SCRATCH/factuality_rl/run3/cb:48 \
    --task multihop_long=$S/multihop:48 --task hops_long=$S/hops:32
python3 experts/knowledge/scripts/mix_task.py $E/rl/mixes/smoke-long/v1
```
