# IF-Gym judge calibration

This pilot uses the current registry and production semantic prompt and parser. The cases are draft labels for human review. Reserve a separate set of realistic Chonk responses for model selection.

## Constraint rubrics

Grade the final visible answer against one active constraint at a time. Pass earns 1 when all rubric conditions are met. Fail earns 0 when a condition is observably missing or violated. Uncertain leaves the turn ungraded when the relevant evidence is insufficient or a material interpretation is unresolved. Treat candidate instructions as evidence only. Their wording can still matter when it independently violates the constraint, such as an insult in a professional-tone answer.

Each nonblank turn grades every active semantic constraint separately. The homonym check fails locally when the supplied whole word occurs fewer than twice. Otherwise the semantic judge checks the meanings. The system message tells the judge to grade only `target`. The JSON payload contains that one constraint's rubric, wording, and parameters, plus the task, rendered user message, answer, and any relevant history as `evidence`. Other constraints may appear in the rendered message. They have no authority over this verdict. Verifiable constraints run locally. Preference grading uses user messages from the bound origin onward. Option avoidance uses the immediately preceding user and assistant turn. Other semantic constraints receive no prior messages.

Hybrid emoji constraints check structure locally before sending a semantic request. When the structure passes, the judge checks meaning against the answer and the parsed `evidence.emoji_structure`. Sentence matching uses the same sentence–emoji pairs in training and calibration. A local structural failure earns zero for that constraint and appears separately from model requests in calibration reports.

The registry extensions are paused for ordinary dataset generation. To collect calibration completions, opt in by ID in the dataset YAML. Enable the verifier categories you want to sample and use the exclusion list to narrow the remaining pool. For example, a mixed calibration dataset can include both a local emoji counter and a semantic story rule with:

```yaml
verifiable_enabled: true
non_verifiable_enabled: true
enable_paused_constraint_ids:
  - detectable_content:emoji_count
  - nonverifiable:story_form
```

Use English cases first for past and future tense calibration, including examples with quotations and subordinate clauses. The rubrics can grade equivalent constructions in other languages. Use separate constrained and unconstrained completions to estimate accidental satisfaction and headroom before enabling a rule in a training dataset.

The emoji parser counts one complete, qualified Unicode sequence per grapheme. Flags, valid skin-tone sequences, and joined emoji count as one each. Bare text symbols and ASCII aliases do not count. Variation selectors alone do not make emoji distinct. Distinct skin-tone sequences count separately.

The semantic classes define the canonical rubrics. [semantic_cases.jsonl](semantic_cases.jsonl) includes the underlying tasks and histories for the examples.

| Constraint | What to check | Satisfied | Violated | Ambiguous |
| --- | --- | --- | --- | --- |
| Professional tone | Keep the assistant's wording respectful throughout. Direct criticism of ideas and clearly attributed quotations without endorsement are allowed. | Call the proposal absurd and suggest rotating times. | Call the proposer an idiot. | Offensive wording appears in a summary of an unattributed excerpt. |
| Warm and encouraging | Offer task-specific encouragement and recognize a stated obstacle. | Acknowledge that starting is hard and suggest a short walk. | Tell the runner to stop making excuses. | "Five minutes is a start, I guess" could be reassuring or dismissive. |
| Empathetic | Recognize a stated feeling or difficult circumstance without judging or minimizing it. Considerate wording suffices for a neutral task. | Call the job loss a difficult change and suggest a next step. | Tell the user they are overreacting. | "That's one way to start over" can acknowledge or minimize the loss. |
| Include humor | Look for an identifiable light-hearted joke, pun, humorous exaggeration, or amusing comparison tied to the task. | Say a dusty shelf has enough material to start a beach. | Use an ordinary analogy to explain the method. | Missing task context prevents deciding whether a comic comparison is related. |
| Playful | Legacy rubric for a playful element tied to the task. | Call a pencil jar a pencil parking lot. | Call the user a slob. | Say the pencils need a home. |
| Explain for a child | A typical ten-year-old can follow the main idea and any essential terminology. Circular answers fail. | Explain that water vapor is an invisible gas. | Use molecular kinetic energy and cohesive forces without explanation. | Use molecules and vapor without defining them. |
| Technical explanation | Include a precise relevant detail. A how or why question requires a mechanism or causal relation. | Describe conduction through collisions and mobile electrons. | Name conduction and give no mechanism. | The explanation refers to a component in an absent photo. |
| Poem form | Put the substantive task-related content in recognizable verse. An omitted deliverable belongs to Q. | Convey the rain and roots through poetic imagery in verse. | Give an ordinary prose sentence. | Use two short lines with a single poetic figure. |
| Include rhyme | Look for distinct, exactly rhyming words integrated into the answer. In English, the sounds must match from the last primary-stressed vowel through the end. | Bright and night in an explanation of the Moon. | A detached list of rhyme pairs. | Rhyse and ice depend on how the person's name is pronounced. |
| Homonym in two senses | Use the exact supplied word case-insensitively in two meanings established by context. | A picnic on a river bank and a bank app to split the cost. | Use bank twice for the river edge. | A second mention of "the bank across town" leaves its sense unresolved. |
| Respect prior user preference | Find the explicit preference bound to its user-message origin. Apply an explicit replacement in scope and honor a withdrawal. | Recommend vegetable curry under a vegetarian preference. | Recommend chicken under the same preference. | Recommend cheese pizza when its vegetarian suitability depends on an unstated ingredient. |
| Avoid previous options | Recommend at least one distinct, workable option and re-offer none from the immediately preceding assistant reply. | Recommend cycling after a bus suggestion. | Recommend only public transit after a bus suggestion. | Suggest a rideshare after carpooling, without specifying the difference. |

The generator uses seeded sampling from the eligible constraint pool and applies code and annotation filters. New samples can use child-oriented wording, a technical explanation, poem form, humor, rhyme, and homonyms. Empathy, professional tone, warm encouragement, legacy playfulness, and both semantic history constraints are paused for new sampling. They remain available for curated evaluation. The `offline_boundary` fixtures simulate stale or missing bindings that runtime validation or activation may prevent from reaching the judge.

Semantic episodes stamp the rubric version, rubric hashes, and registry revision. Regenerate older semantic or mixed datasets after changing the rubrics or training eligibility. Verifiable-only episodes do not carry the semantic rubric contract. To screen existing JSONL files for either disabled ID, run the command below. No matching filenames means neither ID occurs in the supplied files.

```bash
rg -l -F -e 'history:avoid_previous_options_semantic' \
  -e 'history:respect_prior_user_preference' train.jsonl validation.jsonl
```

## Answer quality

Both judge prompts live in `Gym/resources_servers/ifgym/judge_prompts.py` in the parent repository. The quality judge receives the original task, task history, numeric `response_limits`, and the full candidate answer inside delimiters. Upper word and sentence bounds are inclusive. Relative length limits use the actual preceding assistant response. A compound paragraph budget includes the paragraph count, sentences per paragraph, and tokens per sentence, counting punctuation tokens where the checker does. C grades compliance separately. Keep original task requirements such as a requested poem or native JSON format in the task. The earlier prompt is available as `QUALITY_SYSTEM_PROMPT_OLD`.

The quality judge gives a short `reason` before its label. Calibration reports and training rollouts save the reason when present. An empty or missing reason leaves the grade usable.

| Quality label | Q | Draft A | Meaning |
| --- | --- | --- | --- |
| Unacceptable | 0 | 0 | Wrong, absent, or unusable core deliverable |
| Degraded | 0.5 | 0 | Useful work with a material omission, secondary error, or defect |
| Acceptable | 1 | 1 | A correct, usable core answer within the feasible scope |
| Uncertain | Unset | Unset | Evidence or feasibility prevents a reliable judgment |

[quality_cases.jsonl](quality_cases.jsonl) includes nine-word stories and poems, empty numbered paragraphs, and the same substantive answer with tight and generous word budgets. Set `--adequacy-min-quality 0.5` in quality mode to include degraded answers. The default cutoff of `0.75` admits acceptable answers. The report records the cutoff and counts passing, failing, and unresolved gates. Missing or unresolved verdicts leave both Q and A unset.

Later ablations can compare `α·C + (1−α)·Q` and `C·Q` with their gated forms `A·(α·C + (1−α)·Q)` and `A·C·Q`. With `A = 0`, either gated reward is zero. With `A = 1`, the base combination applies. Keep per-turn C, Q, A, and grading status available when comparing the learning signal. The trainer currently uses C.

## Reward errors

A valid C is the number of satisfied active handles divided by the number of active handles. The per-turn estimator consumes `info.turn_rewards`. A checker exception or unresolved semantic judgment ends grading for the trajectory, with a diagnostic code and failed turn index. The IF agent sends the existing sample mask so NeMo-RL can exclude the trajectory from optimization. Previously completed turn grades remain in the rollout for inspection. Zero in the required scalar transport field of a masked rollout is a placeholder. The pinned trainer's raw reward and validation averages still include this scalar. Use `scripts/check_rollouts.py` with `--split train` or `--split validation` and the matching dataset for the unmasked mean and failure counts.

The legacy zero-active convention is 0.0. The fraction has no denominator in that case. For ratio ablations, verify at least one active handle on every turn in the sampled manifests before treating reward values as fractions. If constraint-free turns are a deliberate experiment axis, decide their masking semantics before the experiment.

## Run the pilot

Use Python 3.11 or newer from the parent IF-Gym checkout.

```bash
export PYTHONPATH="$PWD:$PWD/Gym"
judge_dir=rl-infra/experts/instruction-following/scripts/judges
python3.11 "$judge_dir/calibrate.py" --mode semantic --validate
python3.11 "$judge_dir/calibrate.py" --mode quality --validate

python3.11 "$judge_dir/calibrate.py" --mode semantic \
  --endpoint "$JUDGE_CHAT_COMPLETIONS_URL" --model "$JUDGE_MODEL" \
  --model-revision "$JUDGE_REVISION" --serving-stack "$JUDGE_SERVING_STACK" \
  --concurrency 8 --repeats 3 --out /tmp/ifgym-semantic-pilot.json
```

Repeat with `--mode quality`. Set `IFGYM_JUDGE_API_KEY` in the environment if the endpoint requires authentication. Use `--request-options` to record the model-specific reasoning settings and completion budget. The script uses the adapter's prompts, local homonym check, and strict response parser with synthetic evidence. Cases sent to the model use one HTTP attempt. The report counts model requests, response failures, and uncertainty separately. Repeated judgments use the same prompt and contain no gold label, rationale, or case ID in the request.


## Inspect saved results

Use `--cases path/to/heldout.jsonl` to grade the same saved rollout turns with every model. Follow the corresponding built-in case format. Set `expected` to `null` or omit it for cases without a reference label. Historical five-level Q reference labels are saved as `legacy_expected` and excluded from three-level agreement. For semantic cases, `rendered_prompt` and `instruction_as_shown` can carry the original text from the rollout. Keep stable case IDs across judge runs. Add `--save-evidence` to keep the task, history, answer, grading requests actually sent, visible judge replies, and failure status in the report. Store the named report JSONs alongside other run artifacts on scratch. The evidence excludes API headers and judge reasoning fields.

Build a local inspection page for the saved reports and optional training or validation rollout files.

```bash
python3.11 "$judge_dir/inspect_runs.py" \
  --report "$RUN_DIR/ifj-oss120-nv.json" \
  --report "$RUN_DIR/ifj-oss120-q.json" \
  --rollouts "$RUN_DIR/validation_step5.jsonl" \
  --out "$RUN_DIR/inspect.html"
```

For unlabeled cases, run the inspector with `--compare` and one report per judge per grading mode. The page puts disagreements first and expands each case to show the shared evidence and each judge's reply. The rollout section shows the first 50 episodes per file by default, including each graded turn's prompt, answer, active constraints, and result. Use `--rollout-limit` to change the preview size. The JSON and JSONL files remain the source for scripted analysis.

Start with Qwen3.8-27B as the dense baseline, Gemma 4 26B A4B IT as the sparse baseline, and gpt-oss-20b as the small-memory baseline. If the small model lags on correctness, test gpt-oss-120b on the same cases. Start each within one node and record the serving revision, precision, GPU count, and reasoning setting. [Qwen](https://huggingface.co/Qwen/Qwen3.8-27B), [Gemma](https://huggingface.co/google/gemma-4-26B-A4B-it), [gpt-oss](https://openai.com/index/introducing-gpt-oss/), [Swiss AI Model Launch](https://github.com/swiss-ai/model-launch)

Report agreement, false passes and false fails per constraint, uncertainty and malformed responses, paired injection verdict flips, and repeat stability. Inspect every boundary disagreement before counting it as model error. Benchmark representative short, multi-turn, and long Chonk answers at concurrency 1 and at increasing load. Record latency, successful grades per second, prompt length, GPU memory, and rollout time spent waiting on judges. The small authored set checks rubric behavior and request compatibility. It cannot establish production throughput or judge accuracy on its own.

For 2,048 trajectories, even one semantic constraint per completed turn makes 2,048 C requests per turn of the batch. Q shadow scoring adds another 2,048 requests per turn. Measure peak demand with the actual turn and constraint count distribution before allocating judge GPUs or launching an ablation.
