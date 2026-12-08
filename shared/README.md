# shared

Pieces that several experts take in. A piece only one expert uses goes into that expert's folder instead
(for example `experts/stem/frames/`).

| Folder | Contents |
|---|---|
| `frames/` | Apertus 2 system frames (thinking level, tools); a dataset names one as its `system_prompt_file` |
| `chat-templates/` | Chat templates a recipe names as `chat_template`: `apertus15-thinking.jinja`, the Apertus 1.5 SFT training format |
| `judges/` | The LLM judge: `llm-judge.yaml` (the grader), `servers/<model>.yaml` (the judge model's vLLM server), `judge_stats.py` (load of each replica, after a run) |
| `prompts/` | Few-shot prompts (GSM8K, the STEM mix) |
| `scripts/` | Judge model staging, checkpoint conversion, few-shot stripping; `analysis/` (rollouts, timings), `network/` (network tests), `sandbox/` (OpenSandbox pod probes) |
| `debug/` | `score-text.yaml`: the trainer's log-probabilities of plain text, not a training task |
| `sft-checkpoint/` | Hand-run tests of an SFT checkpoint before RL starts from it: HF conversion, a vLLM server on one node, chat, AIME, an audit of tokenized SFT data. Not used by RL runs. Its README is also the reference for the Apertus 2 message format |
