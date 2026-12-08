# Storage for future Clariden runs

New runs separate active data and logs from large checkpoints. Existing saved plans keep their recorded paths, including historical checkpoint locations. The active Chonk test 4136277 keeps its frozen paths.

| Files | Default location |
| --- | --- |
| Durable generated source episodes | `/capstor/store/cscs/swissai/infra01/users/$USER/datasets/ifgym/outputs/` |
| Prepared working datasets | `/iopsstor/scratch/cscs/$USER/datasets/ifgym/nemo-gym/` |
| Logs, raw rollouts, W&B files and work files | The run's iopsstor `OUT` directory |
| Periodic and final checkpoints | `/capstor/scratch/cscs/$USER/ifgym/checkpoints/<run>/` |
| Verified archive after the job exits | `/capstor/store/cscs/swissai/infra01/users/$USER/ifgym/runs/<run>/` |

Standard tasks use `NEMO_RL_CHECKPOINT_ROOT/<RUN>`. An explicit `NEMO_RL_CHECKPOINT_DIR` takes precedence. The expert enables `NEMO_RL_ROLLOUT_ROOT=$OUT/rollouts`; each run gets its own suffix, so raw rollout dumps remain on iopsstor when checkpoints use Capstor scratch. HANGANG retains its existing paths.

The curriculum records its complete per-run `checkpoint_root` in `plan.json`. Each phase and its resume source use that root. `--checkpoint-root PATH` overrides it for a new Clariden run. A resume preserves saved phase paths; plans from before this field existed retain their original `OUT/checkpoints` root.

Queue the archive on the transfer partition after the training job, including a separate checkpoint tree when one was requested:

```bash
bash experts/instruction-following/scripts/archive-run.sh "$OUT" \
  --after-job "$TRAINING_JOB_ID" \
  --checkpoints "/capstor/scratch/cscs/$USER/ifgym/checkpoints/$RUN"
```

The transfer uses an `afterany` dependency, so failed and DEBUG jobs can retain their logs too. It verifies the copy with checksums and writes `ARCHIVE_COMPLETE.txt`. It preserves source files. A DEBUG run with no checkpoints can omit `--checkpoints`.
