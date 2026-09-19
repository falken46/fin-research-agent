"""分析计划。原 mini-claude-code 的 todo 测试迁移到新格式。"""

import json

from harness.contracts import ToolCall
from harness.dispatcher import Dispatcher
from harness.planning import REMIND_AFTER_ROUNDS, after_round, register_planning_tools, render
from harness.session import Session
from harness.tools import Registry


def build():
    registry = Registry()
    register_planning_tools(registry)
    session = Session(id="s", profile="t", enabled_tools=frozenset({"todo_write", "todo_update"}))
    return Dispatcher(registry=registry), session


def run(dispatcher, session, name, payload):
    return dispatcher.execute(ToolCall(id="c", name=name, arguments=json.dumps(payload)), session)


def test_todo_write_and_update():
    dispatcher, session = build()
    items = [
        {"id": "1", "text": "plan", "status": "in_progress"},
        {"id": "2", "text": "verify", "status": "pending"},
    ]

    created = run(dispatcher, session, "todo_write", {"items": items})
    updated = run(dispatcher, session, "todo_update", {"id": "1", "status": "completed"})

    assert "[>] #1: plan" in created.data["plan"]
    assert "[x] #1: plan" in updated.data["plan"]
    assert session.plan[0]["status"] == "completed"


def test_todo_rejects_multiple_in_progress():
    dispatcher, session = build()
    items = [
        {"id": "1", "text": "first", "status": "in_progress"},
        {"id": "2", "text": "second", "status": "in_progress"},
    ]

    result = run(dispatcher, session, "todo_write", {"items": items})

    assert result.error.code == "invalid_arguments" and "in_progress" in result.error.message
    assert session.plan == []


def test_update_that_breaks_rules_leaves_plan_unchanged():
    dispatcher, session = build()
    run(dispatcher, session, "todo_write", {"items": [
        {"id": "1", "text": "a", "status": "in_progress"},
        {"id": "2", "text": "b", "status": "pending"}]})  # fmt: skip

    result = run(dispatcher, session, "todo_update", {"id": "2", "status": "in_progress"})

    assert result.error.code == "invalid_arguments"
    assert [item["status"] for item in session.plan] == ["in_progress", "pending"]


def test_update_unknown_id_lists_existing_ids():
    dispatcher, session = build()
    run(dispatcher, session, "todo_write", {"items": [{"id": "1", "text": "a"}]})

    result = run(dispatcher, session, "todo_update", {"id": "9", "status": "completed"})

    assert "现有：1" in result.error.message


def test_plans_are_per_session_not_global():
    dispatcher, first = build()
    second = Session(id="s2", profile="t", enabled_tools=first.enabled_tools)

    run(dispatcher, first, "todo_write", {"items": [{"id": "1", "text": "a"}]})

    assert second.plan == []  # 原实现是模块级全局列表，这里会串


def test_reminder_only_when_plan_has_open_items():
    session = Session(id="s", profile="t")
    assert all(after_round(session, {"query"}) is None for _ in range(REMIND_AFTER_ROUNDS))

    session.plan = [{"id": "1", "text": "a", "status": "pending"}]
    after_round(session, {"todo_write"})  # 真实流程里计划经 todo_write 写入，计数随之清零
    results = [after_round(session, {"query"}) for _ in range(REMIND_AFTER_ROUNDS)]

    assert results[:-1] == [None] * (REMIND_AFTER_ROUNDS - 1) and results[-1] is not None
    assert after_round(session, {"todo_update"}) is None


def test_render_empty_plan():
    assert render([]) == "（暂无计划）"
