"""trace 回放：cli.py trace 按时间线列出问题、计划、调用、权限、SQL、子 Agent 与回答。"""

import json
import xml.etree.ElementTree as ET

import pytest

from cli import estimate_cost, main
from domain.assembly import build, new_session
from harness.trace_view import load_events, render
from scripts.render_demo_svg import select, to_svg
from scripts.synthetic_demo import generate
from tests.fakes import ScriptedModel, call_reply, text_reply


@pytest.fixture
def runtime(tmp_path):
    return tmp_path / "runtime"


def test_trace_command_replays_scripted_session(runtime, capsys):
    plan = {"items": [{"id": "1", "text": "查 ROE", "status": "in_progress"}]}
    replies = [
        call_reply(("todo_write", json.dumps(plan, ensure_ascii=False)),
                   ("load_skill", '{"name": "financial_metrics"}')),
        text_reply("样本乙 ROE 为 30%"),
    ]  # fmt: skip
    bundle = build(model=ScriptedModel(replies), runtime_dir=runtime)
    session = new_session(bundle)
    bundle.agent.run(session, "样本乙 ROE 是多少")
    capsys.readouterr()

    assert main(["trace", session.id, "--runtime", str(runtime)]) == 0

    out = capsys.readouterr().out
    for expected in ("问题：样本乙 ROE 是多少", "▶ todo_write", "[>] #1: 查 ROE", "权限：allow",
                     "加载口径手册：financial_metrics", "回答：", "样本乙 ROE 为 30%",
                     "══ 结束：completed", f"快照 {session.snapshot_sha or '未知'}"):  # fmt: skip
        assert expected in out


def test_synthetic_trace_can_be_replayed_directly(tmp_path, capsys):
    path = generate(tmp_path / "example.trace.jsonl")
    before = path.read_bytes()
    events = load_events(path)
    assert events[-1]["payload"]["stop_reason"] == "completed"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    sql = next(e["payload"] for e in events if e["type"] == "sql_executed")
    assert sql["rows"] == 2 and sql["params"] == ["样本甲"]
    assert sql["tool_call_id"] == "demo-read"
    assert main(["trace", str(path)]) == 0
    out = capsys.readouterr().out
    for token in (
        "合成演示",
        "demo_revenue",
        "权限：allow",
        "SQL：SELECT",
        "同比增长 25.00%",
    ):
        assert token in out
    svg = to_svg(select(render(events).splitlines()), str(path))
    assert "合成演示" in svg and "真实运行" not in svg and str(tmp_path) not in svg
    assert ET.fromstring(svg).tag.endswith("svg")
    with pytest.raises(FileExistsError):
        generate(path)
    assert path.read_bytes() == before


def test_missing_trace_is_reported(runtime, capsys):
    assert main(["trace", "不存在", "--runtime", str(runtime)]) == 1
    assert "找不到 trace" in capsys.readouterr().out


def test_subagent_events_are_indented_under_parent():
    failure = json.dumps({"ok": False, "error": {"code": "timeout", "message": "超时"}})
    events = [
        {"session_id": "s1", "type": "subagent_started", "turn": 1, "payload": {
            "child_session_id": "s1-sub1", "task": "查样本乙", "tools": ["query_financials"]}},
        {"session_id": "s1-sub1", "parent_session_id": "s1", "type": "sql_executed", "turn": 1,
         "payload": {"sql": "SELECT 1", "params": ["000000"], "rows": 1, "snapshot_sha": "abc"}},
        {"session_id": "s1-sub1", "parent_session_id": "s1", "type": "tool_finished", "turn": 1,
         "payload": {"ok": False, "error_code": "timeout", "content": failure}},
        {"session_id": "s1", "type": "subagent_finished", "turn": 1, "payload": {
            "child_session_id": "s1-sub1", "stop_reason": "completed",
            "artifact_ids": ["a_12345678"]}},
        {"session_id": "s1", "type": "compaction", "turn": 2, "payload": {
            "ok": True, "before_tokens": 23000, "after_tokens": 4000, "summarized_messages": 11,
            "kept_messages": 6, "artifacts": ["a_12345678"]}},
    ]  # fmt: skip

    lines = render(events).splitlines()

    assert lines[0] == "  ┌ 子 Agent s1-sub1｜工具 query_financials"
    assert "  │     SQL：SELECT 1" in lines and "  │     ✗ timeout：超时" in lines
    assert "  └ 子 Agent s1-sub1 结束：completed｜产物 a_12345678" in lines
    assert lines[-1].startswith("[压缩] 估算 23000 → 4000 token")


def test_cost_includes_summarizer_calls_made_during_compaction(runtime):
    runtime.mkdir(parents=True)
    trace = runtime / "t.jsonl"
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 0, "cache_hit_tokens": 0}
    event = {"type": "compaction", "ts": "2026-09-19T10:00:00+08:00",  # 周六，空闲时段
             "payload": {"ok": True, "summarizer_model": "deepseek-flash",
                         "summarizer_usage": usage}}  # fmt: skip
    trace.write_text(json.dumps(event) + "\n", encoding="utf-8")

    amount, currency = estimate_cost(trace)

    assert currency == "CNY" and amount == pytest.approx(1.0)


def test_plan_is_shown_in_full_once_then_only_changes():
    first = [{"id": "1", "text": "查 ROE", "status": "in_progress"},
             {"id": "2", "text": "排序", "status": "pending"}]  # fmt: skip
    second = [{**first[0], "status": "completed"}, first[1]]
    events = [{"session_id": "s1", "type": "plan_updated", "turn": 1, "payload": {"plan": plan}}
              for plan in (first, second)]  # fmt: skip

    lines = render(events).splitlines()

    assert "      [ ] #2: 排序" in lines  # 第一次完整列出
    assert lines[-2:] == ["    计划：[x] #1: 查 ROE", "      （已完成 1/2）"]
