"""Build a local HTML inspector from calibration reports and Gym rollout JSONL."""

import argparse
import json
from collections import Counter, defaultdict
from html import escape
from itertools import islice
from pathlib import Path


def show(value):
    return escape(str(value) if value is not None else "—")


def block(title, value):
    if value is None or value in ([], {}):
        return ""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2)
    return f"<h4>{show(title)}</h4><pre>{show(text)}</pre>"


def calibration_section(path):
    report = json.loads(path.read_text())
    overall = report["overall"]
    cases = []
    for row in sorted(report["rows"], key=lambda row: row["expected"] == row["actual"]):
        title = f'{row["case_id"]} · {row["group"]} · repeat {row["repeat"]}'
        verdict = f'{row["expected"]} → {row["actual"] or row["failure"] or "unresolved"}'
        evidence = row.get("evidence") or {}
        case = evidence.get("case", {})
        body = block("Task", case.get("task")) + block("History", case.get("history"))
        body += block("Candidate answer", case.get("answer"))
        body += block("Label rationale", case.get("rationale"))
        body += block("Judge request", evidence.get("judge_request"))
        body += block("Visible judge response", evidence.get("judge_answers"))
        body += block("Result", {
            key: row.get(key) for key in (
                "quality", "adequacy", "failure", "latency_seconds", "response_model", "request_sha256"
            )
        })
        cases.append(f"<details><summary>{show(title)} <span>{show(verdict)}</span></summary>{body}</details>")

    header = f'{report["model"]} · {report["mode"]} · {overall["requests"]} requests · {overall["p95_seconds"]:.2f}s p95'
    if overall["agreement"] is not None:
        header += f' · {overall["agreement"]:.0%} agreement with draft labels'
    if report.get("adequacy_min_quality") is not None:
        header += f' · A cutoff {report["adequacy_min_quality"]:g}'
    return f"<section><h2>{show(path.stem)}</h2><p>{show(header)}</p>{''.join(cases)}</section>"


def comparison_section(paths):
    reports = [(path, json.loads(path.read_text())) for path in paths]
    indexes_by_mode = defaultdict(list)
    grouped = {}
    for index, (path, report) in enumerate(reports):
        indexes_by_mode[report["mode"]].append(index)
        for row in report["rows"]:
            key = (report["mode"], row["case_id"], row["repeat"])
            if index in grouped.setdefault(key, {}):
                raise ValueError(f"Duplicate row {key} in {path}")
            grouped[key][index] = row
    for mode, indexes in indexes_by_mode.items():
        if len(indexes) < 2 or len({reports[i][1].get("cases_sha256") for i in indexes}) != 1:
            raise ValueError(f"Supply at least two {mode} reports for the same case file")

    def status(key, rows):
        grades = [rows.get(index, {}).get("actual") for index in indexes_by_mode[key[0]]]
        if any(grade is None or grade == "uncertain" for grade in grades):
            return "unresolved"
        return "agreement" if len(set(grades)) == 1 else "disagreement"

    order = {"disagreement": 0, "unresolved": 1, "agreement": 2}
    counts = defaultdict(Counter)
    cases = []
    for key, rows in sorted(grouped.items(), key=lambda item: (order[status(*item)], item[0])):
        state = status(key, rows)
        counts[key[0]][state] += 1
        columns = []
        for index in indexes_by_mode[key[0]]:
            path, report = reports[index]
            row = rows.get(index)
            label = f'{report["model"]} · {path.name}'
            if row is None:
                columns.append(f'<div><h3>{show(label)}</h3><p>Missing row</p></div>')
                continue
            evidence = row.get("evidence") or {}
            case = evidence.get("case") or {}
            grade = row.get("actual") or row.get("failure") or "unresolved"
            if row.get("quality") is not None:
                grade += f" ({row['quality']:g})"
            body = block("Prompt", case.get("rendered_prompt", case.get("task")))
            body += block("Constraint", {k: case[k] for k in ("constraint_id", "kwargs", "instruction_as_shown", "response_limits") if k in case})
            body += block("Active constraints", case.get("active_constraints"))
            body += block("History", case.get("history")) + block("Candidate answer", case.get("answer"))
            body += block("Judge request (exact)", evidence.get("judge_request"))
            body += block("Visible judge response", evidence.get("judge_answers"))
            columns.append(f'<div><h3>{show(label)} · {show(grade)}</h3>{body}</div>')
        title = f'{key[0]} · {key[1]} · repeat {key[2]} · {state}'
        cases.append(f'<details><summary>{show(title)}</summary><div class="comparison">{"".join(columns)}</div></details>')
    summary = "".join(
        f"<p>{show(mode.title())} · {show(' · '.join(f'{tally[state]} {state}' for state in order))}</p>"
        for mode, tally in sorted(counts.items())
    )
    return f'<section><h2>Model comparison</h2><p>Agreement counts cases where all models gave the same resolved grade.</p>{summary}{"".join(cases)}</section>'


def rollout_section(path, limit):
    rollouts = []
    with path.open() as handle:
        for line in islice((line for line in handle if line.strip()), limit):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if not line.endswith("\n"):
                    break
                raise
            info = row.get("info") or {}
            turns = info.get("turn_details", [])
            sample_id = info.get("sample_id") or row.get("instance_id") or "Unknown sample"
            title = f"{sample_id} · {len(turns)} graded turns"
            masked = info.get("mask_sample") or row.get("mask_sample") or (row.get("instance_config") or {}).get("mask_sample")
            status = "masked" if masked else f'reward {row.get("reward", "—")}'
            body = block("Grade failure", info.get("grade_failure") or row.get("failure_reason"))
            for turn in turns:
                quality = turn.get("quality") or {}
                constraint = turn.get("constraint_score")
                if constraint is None and turn.get("checked"):
                    constraint = turn["passed"] / turn["checked"]
                body += (
                    f'<h3>Turn {show(turn["turn_idx"])} · C {show(constraint)} · Q {show(quality.get("score"))}'
                    f' · A {show(turn.get("adequacy"))} · reward {show(turn["reward"])}</h3>'
                )
                body += block("Prompt", turn["prompt"]) + block("Candidate answer", turn["response"])
                body += block("Active constraints", turn["active_constraints"])
                body += block("Constraint grades", turn["checks"])
                body += block("Quality grade", quality)
            transcript = [
                {"role": item["role"], "content": item.get("content")}
                for item in (row.get("response") or {}).get("output", [])
                if item.get("role") in {"user", "assistant"} and item.get("type", "message") == "message"
            ]
            if info.get("grade_failure") or not turns:
                body += block("Returned messages", transcript)
            rollouts.append(f"<details><summary>{show(title)} <span>{show(status)}</span></summary>{body}</details>")
    return (
        f"<section><h2>{show(path.stem)}</h2><p>Showing {len(rollouts)} saved rollouts.</p>"
        f"{''.join(rollouts)}</section>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", action="append", type=Path, default=[], help="Calibration report JSON; repeat for more runs")
    parser.add_argument("--rollouts", action="append", type=Path, default=[], help="Gym rollout JSONL; repeat for more files")
    parser.add_argument("--rollout-limit", type=int, default=50, help="Maximum displayed rollouts per file")
    parser.add_argument("--compare", action="store_true", help="Compare reports by mode, case ID, and repeat")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not (args.report or args.rollouts) or args.rollout_limit < 1:
        parser.error("Supply at least one report or rollout file and a positive rollout limit")

    if args.compare and len(args.report) < 2:
        parser.error("Comparison requires at least two reports")
    sections = [comparison_section(args.report)] if args.compare else [calibration_section(path) for path in args.report]
    sections.extend(rollout_section(path, args.rollout_limit) for path in args.rollouts)
    with args.out.open("x", encoding="utf-8") as output:
        output.write("""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>IF-Gym experiment inspector</title>
<style>
  :root { color-scheme: light dark; font: 16px system-ui, sans-serif; }
  body { max-width: 74rem; margin: 2rem auto; padding: 0 1rem; }
  section { margin-block: 2rem; }
  section > p { color: GrayText; }
  summary { cursor: pointer; overflow-wrap: anywhere; padding: .6rem 0; }
  summary span { display: inline-block; margin-inline-start: 1rem; color: GrayText; }
  details { border-top: 1px solid color-mix(in srgb, CanvasText 20%, Canvas); }
  details h3, details h4 { margin-block: .8rem .25rem; }
  .comparison { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 28rem), 1fr)); gap: 1rem; }
  .comparison > div { min-width: 0; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; padding: .8rem; background: Field; color: FieldText; }
</style>
</head>
<body><main><h1>IF-Gym experiment inspector</h1>
""" + "\n".join(sections) + "\n</main></body></html>\n")


if __name__ == "__main__":
    main()
