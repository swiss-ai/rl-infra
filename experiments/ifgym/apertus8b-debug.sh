#!/usr/bin/env bash

# PARTITION=debug: use Clariden's debug partition.
# JOB_TIME=01:30:00: request 90 minutes on one node.
# apertus8b: select the one-node Apertus 8B experiment.
# checkpointing.save_period=1: save after every completed GRPO step.
# checkpointing.keep_top_k=1: retain one periodic checkpoint.
# checkpointing.metric_name=null: choose that checkpoint by recency, not validation score.
# policy.dtensor_cfg.env_vars.CUDA_LAUNCH_BLOCKING: report trainer CUDA errors synchronously (slower).
# checkpointing.checkpoint_must_save_by: save and stop around 80 minutes.
PARTITION=debug JOB_TIME=01:30:00 \
  bash "$(dirname "${BASH_SOURCE[0]}")/run.sh" apertus8b \
  checkpointing.save_period=1 \
  checkpointing.keep_top_k=1 \
  checkpointing.metric_name=null \
  '++policy.dtensor_cfg.env_vars.CUDA_LAUNCH_BLOCKING=\"1\"' \
  checkpointing.checkpoint_must_save_by=00:01:20:00
