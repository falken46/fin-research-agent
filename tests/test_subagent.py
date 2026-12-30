"""子 Agent：复用主循环、历史隔离、工具与批准收紧、预算与产物共享。

迁移自 mini-claude-code 的 test_subagent.py：保留「子 Agent 从独立历史开始、主 Agent 只收到结论」
的覆盖意图，改为对同一个 Agent.run 断言；旧的「工具包装调用核心函数」测试随包装层一起删除。
"""

import json

import pytest

from harness.approval import ScriptedApproval
from harness.artifacts import ArtifactStore, register_artifact_tools
from harness.contracts import ToolCall, ToolResult
from harness.dispatcher import Dispatcher
from harness.events import Event, JsonlTrace
from harness.loop import Agent
from harness.model import ModelError
from harness.policy import Policy, Rule
from harness.session import Budget, Session, SessionStore
from harness.subagent import child_tools, register_subagent_tool
from harness.tools import NoArgs, Registry, ToolSpec
from tests.fakes import ListSink, ScriptedModel, call_reply, text_reply

SUB_PROMPT = "子 Agent 提示"


def fake(name, risk, data):
    return ToolSpec(name, name, NoArgs, lambda args, ctx: ToolResult.success(data), risk, 5)


def build(tmp_path, replies, budget=None):
    registry, sink = Registry(), ListSink()
    register_artifact_tools(registry)
    registry.register(fake("fake_query", "read", {"rows": [{"seq": i} for i in range(30)]}))
    registry.register(fake("fake_compute", "compute", {"done": True}))
    registry.register(fake("export_report", "export", {"exported": True}))
    policy = Policy([Rule("allow", risk="read"), Rule("allow", risk="meta"),
                     Rule("ask", risk="compute"), Rule("ask", risk="export")])  # fmt: skip
    model, store = ScriptedModel(replies), SessionStore(tmp_path / "sessions.db")
    dispatcher = Dispatcher(
        registry=registry, events=sink, policy=policy,
        artifacts=ArtifactStore(tmp_path / "artifacts"),
        approval=ScriptedApproval({"fake_compute": True, "export_report": True}),
    )  # fmt: skip
    agent = Agent(model=model, registry=registry, dispatcher=dispatcher,
                  system_prompt="主 Agent 提示", events=sink, store=store)  # fmt: skip
    register_subagent_tool(registry, agent, SUB_PROMPT)
    session = Session(id="s1", profile="t", enabled_tools=frozenset(registry.names()),
                      budget=budget or Budget())  # fmt: skip
    return agent, session, model, sink, store


def spawn(task="查茅台 ROE", tools=None):
    payload = {"task": task} if tools is None else {"task": task, "tools": tools}
    return call_reply(("spawn_subagent", json.dumps(payload, ensure_ascii=False)))


def last_tool_payload(messages):
    return json.loads(messages[-1]["content"])


def run_happy_path(tmp_path):
    replies = [spawn(), call_reply(("fake_query", "{}")), text_reply("茅台 ROE 30%"),
               text_reply("汇总：30%")]  # fmt: skip
    agent, session, model, sink, store = build(tmp_path, replies)
    return agent.run(session, "比较白酒 ROE"), agent, session, model, sink, store


def test_child_runs_the_same_loop_from_a_fresh_history(tmp_path):
    result, _, session, model, _, _ = run_happy_path(tmp_path)

    child_first, parent_last = model.requests[1], model.requests[3]
    assert child_first["system"] == SUB_PROMPT
    assert child_first["messages"] == [{"role": "user", "content": "查茅台 ROE"}]
    child_tools_seen = {tool["function"]["name"] for tool in child_first["tools"]}
    assert "export_report" not in child_tools_seen and "spawn_subagent" not in child_tools_seen
    returned = last_tool_payload(parent_last["messages"])["data"]
    assert returned["summary"] == "茅台 ROE 30%" and len(returned["artifact_ids"]) == 1
    assert "fake_query" not in json.dumps(parent_last["messages"], ensure_ascii=False)
    assert result.answer == "汇总：30%" and len(session.messages) == 4


def test_child_usage_counts_toward_parent_budget(tmp_path):
    _, _, session, _, _, _ = run_happy_path(tmp_path)

    assert session.budget.used_tokens == 4 * 110  # 主 2 次 + 子 2 次模型调用
    assert session.budget.used_tool_calls == 2  # 主：spawn；子：fake_query
    assert session.usage.prompt_tokens == 400


def test_child_artifacts_are_readable_by_parent(tmp_path):
    _, agent, session, _, _, _ = run_happy_path(tmp_path)
    artifact_id = json.loads(session.messages[2]["content"])["data"]["artifact_ids"][0]

    read = agent.dispatcher.execute(
        ToolCall(id="r", name="read_artifact", arguments=json.dumps({"artifact_id": artifact_id})),
        session,
    )

    assert read.ok and read.data["total"] == 30


def test_child_session_is_persisted_and_traced_under_parent(tmp_path):
    _, _, _, _, sink, store = run_happy_path(tmp_path)

    assert store.load("s1-sub1").parent_id == "s1"
    child_events = [e for e in sink.events if e.session_id == "s1-sub1"]
    assert child_events and all(e.parent_session_id == "s1" for e in child_events)
    types = sink.types()
    assert types.index("subagent_started") < types.index("subagent_finished")
    finished = next(e for e in sink.events if e.type == "subagent_finished")
    assert finished.session_id == "s1" and finished.payload["stop_reason"] == "completed"


def test_child_events_go_into_parent_trace_file(tmp_path):
    trace = JsonlTrace(tmp_path / "traces")

    trace.emit(Event(session_id="s1-sub1", type="session_start", parent_session_id="s1"))

    assert (tmp_path / "traces" / "s1.jsonl").exists()
    assert not (tmp_path / "traces" / "s1-sub1.jsonl").exists()


def test_child_approval_is_always_denied_even_when_parent_would_approve(tmp_path):
    replies = [call_reply(("fake_compute", "{}")), spawn(), call_reply(("fake_compute", "{}")),
               text_reply("计算被拒"), text_reply("完成")]  # fmt: skip
    agent, session, model, _, store = build(tmp_path, replies)

    agent.run(session, "算一下")

    assert last_tool_payload(model.requests[1]["messages"])["ok"] is True  # 主会话获批
    child_payload = last_tool_payload(model.requests[3]["messages"])
    assert child_payload["error"]["code"] == "approval_rejected"
    assert store.load("s1-sub1").approvals[0]["approver"] == "auto_deny"
    assert agent.dispatcher.approval.answers["fake_compute"] is True  # 主调度器未被改动


def test_tool_set_excludes_export_and_spawn():
    parent = frozenset({"fake_query", "export_report", "spawn_subagent"})

    assert child_tools(parent, None) == {"fake_query"}
    assert child_tools(parent, ["fake_query"]) == {"fake_query"}
    for refused in (["export_report"], ["spawn_subagent"], ["not_enabled"]):
        with pytest.raises(ValueError):
            child_tools(parent, refused)


def test_requesting_forbidden_tool_is_rejected_without_starting_child(tmp_path):
    agent, session, model, sink, _ = build(
        tmp_path, [spawn(tools=["export_report"]), text_reply("好")]
    )

    agent.run(session, "导出")

    payload = last_tool_payload(model.requests[1]["messages"])
    assert payload["error"]["code"] == "invalid_arguments"
    assert "subagent_started" not in sink.types()


def test_parent_budget_exhaustion_stops_child(tmp_path):
    replies = [spawn(), call_reply(("fake_query", "{}")), call_reply(("fake_query", "{}"))]
    agent, session, _, sink, _ = build(tmp_path, replies, budget=Budget(max_session_tokens=300))

    result = agent.run(session, "查很多")

    assert result.stop_reason == "budget_exceeded"
    assert last_tool_payload(session.messages)["error"]["code"] == "subagent_incomplete"
    finished = next(e for e in sink.events if e.type == "subagent_finished")
    assert finished.payload["stop_reason"] == "budget_exceeded"


def test_unknown_child_usage_returns_structured_error_then_pauses(tmp_path):
    replies = [spawn(), ModelError("503"), text_reply("子任务失败，改为直接查询")]
    agent, session, model, _, _ = build(tmp_path, replies)

    result = agent.run(session, "查茅台")

    error = json.loads(session.messages[2]["content"])["error"]
    assert error["code"] == "subagent_incomplete" and "model_error" in error["message"]
    assert result.stop_reason == "needs_review"
    assert agent.resume(session.id) == result and len(model.requests) == 2
