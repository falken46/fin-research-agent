"""Read-only offline compatibility check. Run with Python from the AgentLens environment."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from agentlens.adapters.agentrx import load_agentrx_trajectory, normalize_agentrx_events
from agentlens.adapters.fin_adapter import parse_fin_events
from agentlens.evaluation.agentrx_labels import load_magentic_ground_truth, parse_agentrx_labels
from agentlens.evaluation.agentrx_scorer import compare_ab_round, load_predictions_jsonl

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]


def magentic(lens):
    data = lens / "AgentRx-src/data"
    labels = load_magentic_ground_truth(data / "ground_truth/magentic_one_ground_truth.json")
    ids = set(
        (lens / "data/agentrx/split-v1/holdout-38.txt").read_text(encoding="utf-8").splitlines()
    )
    held = [label for label in labels if label.trajectory_id in ids]
    if len(held) != 38:
        raise ValueError("AgentLens holdout mismatch")
    lengths = {
        label.trajectory_id: len(
            load_agentrx_trajectory(data / "magentic_dataset", label.trajectory_id).trace.steps
        )
        for label in held
    }
    exp = lens / "experiments/exp01_holdout_r1"
    pair = compare_ab_round(
        *[load_predictions_jsonl(exp / f"group_{a}_round_1.jsonl") for a in "AB"],
        held,
        trial_round=1,
        lengths_by_id=lengths,
    )
    return dict(
        labels=len(labels),
        holdout=len(held),
        exact_steps=[pair.a_metrics.step_exact_hits, pair.b_metrics.step_exact_hits],
        exact_categories=[pair.a_metrics.category_exact_hits, pair.b_metrics.category_exact_hits],
        fixed=len(pair.b_fixed_step_ids),
        regressed=len(pair.b_regressed_step_ids),
    )


def tau(lens):
    data = lens / "AgentRx-src/data"
    # Inference path: consume only role, content and action fields. Keep system at step 1.
    lengths = {}
    for sample in read(data / "tau_retail/tau_dataset_failed.json"):
        key = str(sample["task_id"])
        events = []
        for i, msg in enumerate(sample["traj"], 1):
            if msg["index"] != i:
                raise ValueError("unexpected step order")
            text = msg.get("content") or ""
            if msg.get("tool_calls"):
                text += "\n" + json.dumps(msg["tool_calls"], ensure_ascii=False)
            events.append(dict(role=msg["role"], content=text))
        normalized = normalize_agentrx_events(key, events, source_version="tau-compatibility-check")
        if key in lengths:
            raise ValueError("duplicate key")
        lengths[key] = len(normalized.trace.steps)
    # Labels are used only after producing the unlabelled traces.
    truth = read(data / "ground_truth/tau_ground_truth.json")
    for row in truth:
        row["trajectory_id"] = str(row["trajectory_id"])
        for f in row["failures"]:
            if f["failure_category"] == "Instruction Adherence Failure":
                f["failure_category"] = "Instruction/Plan Adherence Failure"
    labels = parse_agentrx_labels(truth)
    if {label.trajectory_id for label in labels} != set(lengths):
        raise ValueError("incomplete task coverage")
    if any(label.root_step > lengths[label.trajectory_id] for label in labels):
        raise ValueError("root out of bounds")
    return dict(
        paired=len(labels),
        steps=sum(lengths.values()),
        last_step_baseline=sum(label.root_step == lengths[label.trajectory_id] for label in labels),
    )


def fin(events):
    # The native adapter accepts only one session. Preserve global ordering separately.
    sessions = defaultdict(list)
    refs = []
    for e in events:
        sid = e["session_id"]
        refs.append((sid, e["seq"]))
        sessions[sid].append(e)
    if len(set(refs)) != len(events):
        raise ValueError("duplicated session/seq")
    mapped = 0
    for group in sessions.values():
        parsed = parse_fin_events(group, source_version="fin-e3")
        mapped += len(parsed.trace.steps)
    if mapped != len(events):
        raise ValueError("dropped steps")
    # Count matched events explicitly. Empty legacy snapshot fields do not imply success.
    forecasts = [e["payload"]["request_id"] for e in events if e["type"] == "budget_forecast"]
    actuals = [e["payload"]["request_id"] for e in events if e["type"] == "budget_actual"]
    if forecasts != actuals or len(forecasts) != len(set(forecasts)):
        raise ValueError("unpaired budget trace")
    checks = [
        (e["payload"].get("details") or {}).get("number_trace")
        for e in events
        if e["type"] == "hook_result" and e["payload"].get("stage") == "before_output"
    ]
    return dict(
        steps=mapped,
        sessions=len(sessions),
        budget_pairs=len(forecasts),
        number_checks=sum(c is not None for c in checks),
        untraced=sum(len(c["untraced"]) for c in checks if c),
        first_timeout=next(
            (
                i
                for i, e in enumerate(events, 1)
                if e["type"] == "tool_finished" and e["payload"].get("error_code") == "timeout"
            ),
            None,
        ),
        first_limit=next(
            (
                i
                for i, e in enumerate(events, 1)
                if e["type"] == "budget_action" and e["payload"]["action"] == "final_only"
            ),
            None,
        ),
    )


def child_check(report: Path | None) -> dict | None:
    """本地 E2 历史样本单独核验。未提供原件时，保留明确的未核状态。"""
    base = report if report is not None else ROOT / "eval/reports/test_e2"
    scores, raw = base / "scores.jsonl", base / "raw"
    if report is None and not scores.exists() and not raw.exists():
        return None
    if not scores.is_file() or not raw.is_dir():
        raise ValueError("E2 child check requires both scores.jsonl and raw/ in --e2-report")
    sample = next((r for r in lines(scores) if r["subagents_spawned"] > 0), None)
    if sample is None:
        raise ValueError("no E2 subagent sample")
    path = raw / sample["profile"] / str(sample["repeat"]) / (sample["question_id"] + ".jsonl")
    if not path.resolve().is_relative_to(raw.resolve()):
        raise ValueError("E2 trace outside archive")
    name = path.relative_to(ROOT if report is None else base).as_posix()
    return dict(sample=name, **fin(lines(path)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lens", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument(
        "--e2-report",
        type=Path,
        help="自备含 scores.jsonl 和 raw/ 的 E2 测试归档。默认查找本地归档，缺失则单列未核。",
    )
    args = parser.parse_args()
    traces = {}
    for run in args.runs:
        for row in lines(run / "scores.jsonl"):
            path = run / row["key"] / "traces" / (row["session_id"] + ".jsonl")
            traces[f"{run.name}/{row['key']}"] = fin(lines(path))
    child = child_check(args.e2_report)
    print(
        json.dumps(
            dict(
                magentic=magentic(args.lens),
                tau=tau(args.lens),
                pilot=traces,
                child_check=child,
                child_check_status="archive_unavailable" if child is None else "checked",
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
