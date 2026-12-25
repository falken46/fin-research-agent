"""在同一批 v1 真实请求上评估两种输入估算。仅读取本地轨迹，不调用模型。"""

import argparse
import json
import sqlite3
import tempfile
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import mean

from eval.e3 import load_jsonl, task_key
from eval.freeze import _NoModel, prompt_source_sha, tool_schema_sha
from eval.runner_case import AgentExecutor
from harness.budget_stages import StagedControl, StagedPolicy, schema_chars
from harness.context import estimate_tokens
from harness.session import Session


def replay_requests(trace, messages, control, prefix):
    """只重建未改写过历史的单会话请求。预测时只能看到该轮已发消息和前一轮用量。"""
    start = trace[0]
    if {e["session_id"] for e in trace} != {start["session_id"]}:
        raise ValueError("multiple sessions")
    if any(
        e["type"] == "compaction"
        or (e["type"] == "budget_action" and e["payload"]["action"] == "shrink")
        for e in trace
    ):
        raise ValueError("rewritten history")
    s = Session(id=start["session_id"], profile="constrained")
    schemas = {
        "explore": control.tools,
        "submit": [t for t in control.tools if t["function"]["name"] == control.policy.submit],
        "reply": [],
    }
    submitted = False
    rows = []
    for event in trace:
        p = event["payload"]
        kind = event["type"]
        if kind == "answer_submitted":
            submitted = True
        elif kind == "budget_action" and p["action"] in ("continue", "final_only"):
            stage = "explore" if p["action"] == "continue" else ("reply" if submitted else "submit")
        elif kind == "budget_forecast":
            logged = p["prompt"]
        elif kind == "model_request":
            sent = p["messages"]
            s.messages = messages[:sent]
            if len(s.messages) != sent:
                raise ValueError("missing messages")
            old = estimate_tokens(s, prefix)
            new = getattr(control.inputs(s, prefix), stage)
            if old != logged:
                raise ValueError("v1 replay differs from trace")
        elif kind == "model_response":
            actual = p["usage"]["prompt_tokens"]
            if not actual:
                raise ValueError("missing usage")
            rows.append(dict(turn=event["turn"], stage=stage, actual=actual, v1=old, v2=new))
            s.context_baseline = actual, sent
            control.record_prefix(schemas[stage])
    if len(rows) != sum(e["type"] == "model_request" for e in trace):
        raise ValueError("unanswered request")
    return rows


def replay(base):
    cfg = json.loads((base / "e3_frozen.json").read_text(encoding="utf-8"))
    if (
        cfg["model"]["prompt_source_sha"] != prompt_source_sha()
        or cfg["model"]["tool_schema_sha"] != tool_schema_sha()
    ):
        raise ValueError("prefix changed")
    scores = load_jsonl(base / "scores.jsonl")
    if [r["key"] for r in scores] != [task_key(t) for t in cfg["plan"]]:
        raise ValueError("partial or reordered run")
    policies = {
        p["arm"]: StagedPolicy(**{k: v for k, v in p.items() if k != "version"})
        for p in cfg["policies"]
        if p["version"] == "v2"
    }
    rows = []
    excluded = {}
    with tempfile.TemporaryDirectory() as tmp:
        agent = (
            AgentExecutor(_NoModel(), Path(tmp) / "unused.duckdb")
            ._bundle("constrained", 1, Path(tmp))
            .agent
        )
        for row in scores:
            if row["version"] != "v1":
                continue
            key = row["key"]
            folder = base / key
            sid = row["session_id"]
            trace = load_jsonl(folder / "traces" / (sid + ".jsonl"))
            tools = agent.registry.schemas(trace[0]["payload"]["tools"])
            prefix = len(agent.system_prompt) + schema_chars(tools)
            uri = (folder / "sessions.db").resolve().as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                messages = [
                    json.loads(x[0])
                    for x in db.execute(
                        "SELECT message FROM messages WHERE session_id=? ORDER BY seq", (sid,)
                    )
                ]
            ctl = StagedControl(policy=policies[row["arm"]], tools=tools, events=None)
            try:
                result = replay_requests(trace, messages, ctl, prefix)
            except ValueError as exc:
                if str(exc) not in ("multiple sessions", "rewritten history"):
                    raise
                excluded[key] = str(exc)
                continue
            rows.extend(dict(task=key, **r) for r in result)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["stage"]].append(r)
    summary = {}
    for stage, case in grouped.items():
        summary[stage] = dict(
            requests=len(case),
            **{
                v: dict(
                    mae=round(mean(abs(r[v] - r["actual"]) for r in case), 2),
                    under=sum(r[v] < r["actual"] for r in case),
                    max_under=max(0, max(r["actual"] - r[v] for r in case)),
                )
                for v in ("v1", "v2")
            },
        )
    return dict(summary=summary, excluded=excluded, requests=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = replay(args.run)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8", newline="\n") as f:
            print(json.dumps(report, indent=2), file=f)
    print(report["summary"], report["excluded"])


if __name__ == "__main__":
    main()
