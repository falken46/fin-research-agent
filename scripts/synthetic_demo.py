"""离线运行合成示例。模型、公司、年度数据和用量均为虚构。"""

from __future__ import annotations

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

from harness.contracts import ModelReply, ToolCall, ToolResult, Usage
from harness.dispatcher import Dispatcher
from harness.events import Event
from harness.loop import Agent
from harness.policy import Policy, Rule
from harness.session import Session
from harness.tools import NoArgs, Registry

DEFAULT_TRACE = Path("runtime/demo/synthetic.trace.jsonl")
MODEL = "synthetic-local"
QUESTION = "【合成演示】样本甲的两年营业收入分别是多少？增长了多少？"


class DemoModel:
    """首轮申请查询，下一轮只使用工具返回的数值。"""

    def complete(self, *, system, messages, tools):
        if messages[-1]["role"] == "user":
            return ModelReply(
                text="",
                tool_calls=(
                    ToolCall(id="demo-read", name="demo_revenue", arguments="{}"),
                ),
                usage=Usage(48, 10),
                model=MODEL,
                finish_reason="tool_calls",
            )
        reply = json.loads(messages[-1]["content"])
        if not reply["ok"]:
            raise RuntimeError("合成示例查询未成功")
        first, last = reply["data"]["rows"]
        growth = (last["revenue"] / first["revenue"] - 1) * 100
        summary = (
            f"合成数据中，样本甲 {first['year']} 年营业收入为 {first['revenue']} 万元，"
            f"{last['year']} 年为 {last['revenue']} 万元，同比增长 {growth:.2f}%。"
        )
        return ModelReply(
            text=summary, model=MODEL, finish_reason="stop", usage=Usage(80, 24)
        )


class Timeline:
    def __init__(self):
        self.events: list[Event] = []

    def emit(self, event: Event):
        self.events.append(event)


def generate(output: Path = DEFAULT_TRACE) -> Path:
    registry = Registry()

    @registry.tool(
        name="demo_revenue",
        description="只读查询两条合成年报",
        args=NoArgs,
        risk="read",
    )
    def revenue(args, ctx):
        query = "SELECT year, revenue FROM sample WHERE name = ? ORDER BY year"
        params = ["样本甲"]
        with closing(sqlite3.connect(":memory:")) as db:
            db.execute("CREATE TABLE sample (name TEXT, year INTEGER, revenue INTEGER)")
            db.executemany(
                "INSERT INTO sample VALUES (?, ?, ?)",
                [("样本甲", 2017, 80), ("样本甲", 2018, 100)],
            )
            db.row_factory = sqlite3.Row
            rows = [dict(r) for r in db.execute(query, params)]
        ctx.emit(
            "sql_executed",
            sql=query,
            params=params,
            rows=len(rows),
            snapshot_sha="synthetic",
        )
        return ToolResult.success({"rows": rows, "unit": "万元"})

    sink = Timeline()
    policy = Policy([Rule(decision="allow", tool="demo_revenue", risk="read")])
    session = Session(
        id="synthetic",
        profile="synthetic",
        snapshot_sha="synthetic",
        enabled_tools=frozenset({"demo_revenue"}),
    )
    agent = Agent(
        model=DemoModel(),
        registry=registry,
        dispatcher=Dispatcher(registry=registry, events=sink, policy=policy),
        system_prompt="使用合成数据。",
        events=sink,
    )
    result = agent.run(session, QUESTION)
    if not result.succeeded:
        raise RuntimeError(result.stop_reason)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for event in sink.events:
            print(json.dumps(asdict(event), ensure_ascii=False), file=stream)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_TRACE)
    args = parser.parse_args()
    try:
        print(generate(args.output))
    except FileExistsError:
        parser.error("目标文件已存在。请用 --output 选择新路径。")


if __name__ == "__main__":
    main()
