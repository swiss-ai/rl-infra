"""Grade validation turns whose training reward did not need Q."""

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from calibrate import evaluate
from resources_servers.ifgym.judge import quality_chat_request, quality_context


def prepare_jobs(rows, episodes):
    for index, rollout in enumerate(rows):
        info = rollout.get("info") or {}
        if (rollout.get("mask_sample") or info.get("mask_sample") or info.get("grade_failure")
                or (rollout.get("instance_config") or {}).get("mask_sample")):
            continue
        details = info.get("turn_details") or []
        if not details:
            continue
        turns = episodes[info["sample_id"]]
        answers = []
        for turn in details:
            i = len(answers)
            if turn["turn_idx"] != turns[i]["turn_idx"]:
                raise ValueError("validation rollout turns do not match the frozen dataset")
            answer = turn["response"]
            if not turn.get("quality"):
                context = quality_context(turns[i], turns[:i], answers, answer)
                case = {"id": f'{info["sample_id"]}:{turn["turn_idx"]}', "tags": [], **context}
                body = quality_chat_request(context) | {
                    "model": "Qwen3.8-27B", "max_tokens": int(os.environ.get("IFGYM_JUDGE_MAX_TOKENS", "1024")),
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                yield index, turn["turn_idx"], case, body
            answers.append(answer)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollouts", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("judge", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    import calibrate

    endpoint = (args.judge / "endpoint").read_text().strip() + "/chat/completions"
    headers = {"Content-Type": "application/json",
               "Authorization": "Bearer " + (args.judge / "api-key").read_text().strip()}
    calibrate.urlopen = build_opener(ProxyHandler({})).open
    with args.dataset.open() as source:
        episodes = {ep["sample_id"]: ep["turns"] for line in source if line.strip()
                    for ep in [json.loads(line)["episode"]]}

    def grade(job):
        index, turn, case, request = job
        result = evaluate((case, 1, request), "quality", endpoint, 180, headers, 0.75, save_evidence=True)
        return {"rollout": index, "turn": turn, **result}

    with args.rollouts.open() as source, args.output.open("w") as output, ThreadPoolExecutor(4) as pool:
        jobs = prepare_jobs((json.loads(line) for line in source if line.strip()), episodes)
        for result in pool.map(grade, jobs):
            output.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
