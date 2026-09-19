"""主循环。原 mini-claude-code 的循环测试迁移到新格式并扩充。"""

import json

from harness import planning
from harness.dispatcher import Dispatcher
from harness.loop import Agent
from harness.model import ModelError
from harness.session import Budget, Session
from harness.tools import NoArgs, Registry
from tests.fakes import ListSink, ScriptedModel, call_reply, text_reply


def build(replies, enabled=("ping", "todo_write", "todo_update"), budget=None):
    registry = Registry()
    planning.register_planning_tools(registry)

    @registry.tool(name="ping", description="连通性测试", args=NoArgs, risk="read")
    def ping(args, ctx):
        from harness.contracts import ToolResult

        return ToolResult.success({"pong": True})

    sink = ListSink()
    model = ScriptedModel(replies)
    agent = Agent(
        model=model,
        registry=registry,
        dispatcher=Dispatcher(registry=registry, events=sink),
        system_prompt="系统提示",
        events=sink,
    )
    session = Session(
        id="s1", profile="test", enabled_tools=frozenset(enabled), budget=budget or Budget()
    )
    return agent, session, model, sink


def test_text_reply_completes_the_run():
    agent, session, model, _ = build([text_reply("你好")])

    result = agent.run(session, "hi")

    assert result.succeeded and result.answer == "你好"
    assert session.messages[-1] == {"role": "assistant", "content": "你好"}


def test_tool_call_is_executed_and_result_paired_by_id():
    agent, session, model, sink = build([call_reply(("ping", "{}")), text_reply("done")])

    result = agent.run(session, "测一下")

    assert result.answer == "done"
    roles = [m["role"] for m in session.messages]
    assert roles == ["user", "assistant", "tool", "assistant"]
    assert session.messages[2]["tool_call_id"] == session.messages[1]["tool_calls"][0]["id"]
    assert json.loads(session.messages[2]["content"]) == {"ok": True, "data": {"pong": True}}
    assert sink.types()[0] == "session_start" and sink.types()[-1] == "session_end"


def test_reasoning_is_kept_in_history_for_the_next_request():
    replies = [call_reply(("ping", "{}"), reasoning="先测连通"), text_reply("ok")]
    agent, session, model, _ = build(replies)

    agent.run(session, "测一下")

    second_request = model.requests[1]["messages"]
    assert second_request[1]["reasoning_content"] == "先测连通"


def test_system_prompt_and_tools_stay_identical_across_turns():
    agent, session, model, _ = build([call_reply(("ping", "{}")), text_reply("ok")])

    agent.run(session, "测一下")

    first, second = model.requests
    assert first["system"] == second["system"] and first["tools"] == second["tools"]
    assert [t["function"]["name"] for t in first["tools"]] == ["ping", "todo_update", "todo_write"]


def test_todo_write_through_loop_updates_session_plan():
    items = json.dumps({"items": [{"id": "1", "text": "查数", "status": "in_progress"}]})
    agent, session, _, sink = build([call_reply(("todo_write", items)), text_reply("planned")])

    agent.run(session, "先计划")

    assert session.plan == [{"id": "1", "text": "查数", "status": "in_progress"}]
    assert "plan_updated" in sink.types()


def test_reminder_is_appended_after_three_rounds_without_plan_update():
    items = json.dumps({"items": [{"id": "1", "text": "查数", "status": "in_progress"}]})
    replies = [call_reply(("todo_write", items))] + [call_reply(("ping", "{}"))] * 3
    agent, session, _, _ = build(replies + [text_reply("done")])

    agent.run(session, "多步任务")

    reminders = [m for m in session.messages if m["role"] == "user" and "reminder" in m["content"]]
    assert len(reminders) == 1
    assert session.messages[-2] == reminders[0]  # 追加在最后一轮工具结果之后


def test_budget_and_turn_limits_stop_without_counting_as_success():
    endless = [call_reply(("ping", "{}"))] * 10
    by_calls, s1, _, _ = build(endless, budget=Budget(max_tool_calls=2))
    by_turns, s2, _, _ = build(endless, budget=Budget(max_turns=3))

    assert by_calls.run(s1, "x").stop_reason == "budget_exceeded"
    result = by_turns.run(s2, "x")
    assert result.stop_reason == "max_turns" and not result.succeeded


def test_model_error_stops_with_model_error_reason():
    agent, session, _, sink = build([ModelError("传输失败")])

    result = agent.run(session, "x")

    assert result.stop_reason == "model_error" and result.answer is None
    assert "error" in sink.types()


def test_usage_is_accumulated_on_session():
    agent, session, _, _ = build([call_reply(("ping", "{}")), text_reply("ok")])

    agent.run(session, "x")

    assert session.usage.prompt_tokens == 200 and session.budget.used_tokens == 220
