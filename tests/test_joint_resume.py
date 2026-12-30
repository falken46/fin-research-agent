"""父子检查点的联合提交和安全续跑。"""

import json

import pytest

from harness.checkpoint import CheckpointError
from harness.session import SessionStore
from harness.subagent import register_subagent_tool
from tests.fakes import call_reply, text_reply
from tests.test_loop import build
from tests.test_loop_checkpoint import Interrupted, RecordingStore


def task(tmp_path, stop=None, *, budget=None, prompt="child prompt", replies=None):
    if replies is None:
        replies = [spawn(), call_reply(("ping", "{}")), text_reply("child"), text_reply("parent")]
    agent, s, model, sink = build(replies, enabled=("spawn_subagent", "ping"), budget=budget)
    agent.store = RecordingStore(tmp_path / "session.db", stop)
    register_subagent_tool(agent.registry, agent, prompt)
    return agent, s, model, sink


def spawn():
    return call_reply(("spawn_subagent", '{"task":"read"}'))


def cut(tmp_path, phase, **kwargs):
    def stop(current):
        return current.parent_id and current.execution.phase == phase

    agent, s, model, sink = task(tmp_path, stop, **kwargs)
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    agent.store = SessionStore(agent.store.db_path)
    return agent, s.id, model, sink


def test_child_finished_before_parent_receives_result(tmp_path):
    agent, key, model, sink = cut(tmp_path, "completed")
    parent = agent.store.load(key)
    child = agent.store.load(key + "-sub1", parent=parent)
    assert child.budget.parent is parent.budget
    assert parent.budget.used_tokens == 330 and parent.budget.used_tool_calls == 2
    assert parent.usage.prompt_tokens == 300 and child.usage.prompt_tokens == 200
    assert agent.resume(key).answer == "parent"
    end = agent.store.load(key)
    assert (end.budget.used_tokens, end.usage.prompt_tokens, end.budget.used_tool_calls) == (
        440,
        400,
        2,
    )
    assert end.subagents_spawned == 1 and len(model.requests) == 4
    assert json.loads(end.messages[2]["content"])["data"]["summary"] == "child"
    assert sink.types().count("subagent_started") == 1
    assert agent.resume(key).answer == "parent" and len(model.requests) == 4


@pytest.mark.parametrize(
    "phase", ["ready", "tools_pending", "tools_done", "output_check", "output_ready"]
)
def test_resume_child_from_confirmed_step(tmp_path, phase):
    agent, key, model, sink = cut(tmp_path, phase)
    assert agent.resume(key + "-sub1").stop_reason == "needs_review"
    assert agent.resume(key).answer == "parent"
    assert len(model.requests) == 4 and sink.types().count("tool_started") == 2
    child = agent.store.load(key + "-sub1")
    assert child.turn == 2 and child.execution.final_answer == "child"
    assert agent.store.load(key).budget.used_tokens == 440


@pytest.mark.parametrize("phase", ["model_pending", "tool_pending"])
def test_unknown_child_work_is_held(tmp_path, phase):
    agent, key, model, sink = cut(tmp_path, phase)
    parent = agent.store.load(key)
    child = agent.store.load(key + "-sub1", parent=parent)
    count = len(model.requests)
    assert agent.resume(key).stop_reason == "needs_review"
    assert agent.resume(key).stop_reason == "needs_review"
    assert agent.store.load(key) == parent and agent.store.load(child.id) == child
    assert len(model.requests) == count and sink.types().count("subagent_started") == 1


def test_joint_transaction_rolls_back_after_child_write(tmp_path):
    from harness.db import connect

    agent, s, model, _ = task(tmp_path)
    with connect(agent.store.db_path) as con:
        con.executescript("""
        CREATE TRIGGER fail_join BEFORE INSERT ON session_checkpoints
        WHEN NEW.session_id='s1' AND EXISTS(
          SELECT 1 FROM session_checkpoints WHERE session_id='s1-sub1'
          AND json_extract(payload,'$.execution.phase')='tools_pending'
        ) BEGIN SELECT RAISE(ABORT,'parent commit failed'); END;
        """)
    with pytest.raises(CheckpointError):
        agent.run(s, "q")
    stored = agent.store.load(s.id)
    child = agent.store.load(s.id + "-sub1", parent=stored)
    assert child.execution.phase == "model_pending"
    assert stored.budget.used_tokens == 110 and child.budget.used_tokens == 0
    assert stored.usage.prompt_tokens == 100 and stored.budget.used_tool_calls == 1
    assert agent.resume(s.id).stop_reason == "needs_review" and len(model.requests) == 2


def test_sibling_checkpoint_only_resumes_current_call(tmp_path):
    def stop(s):
        return s.id == "s1-sub2" and s.execution.phase == "completed"

    first = ("spawn_subagent", '{"task":"one"}')
    second = ("spawn_subagent", '{"task":"two"}')
    agent, s, model, sink = task(
        tmp_path,
        stop,
        replies=[
            call_reply(first, second),
            text_reply("one"),
            text_reply("two"),
            text_reply("parent"),
        ],
    )
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    stored = agent.store.load(s.id)
    assert stored.execution.completed_tools == 1
    assert stored.execution.child.child_id == "s1-sub2"
    assert stored.budget.used_tokens == 330 and stored.subagents_spawned == 2
    with pytest.raises(CheckpointError):
        agent.store.load("s1-sub1", parent=stored)
    agent.store = SessionStore(agent.store.db_path)
    assert agent.resume(s.id).answer == "parent"
    end = agent.store.load(s.id)
    assert [
        json.loads(m["content"])["data"]["summary"] for m in end.messages if m["role"] == "tool"
    ] == ["one", "two"]
    assert end.budget.used_tokens == 440 and end.budget.used_tool_calls == 2
    assert len(model.requests) == 4 and sink.types().count("subagent_started") == 2


@pytest.mark.parametrize("drift", ["task", "prompt", "digest", "usage", "unlinked"])
def test_mismatch_never_reexecutes(tmp_path, drift):
    from dataclasses import replace

    from harness.contracts import Usage

    agent, key, model, _ = cut(tmp_path, "tools_done")
    p = agent.store.load(key)
    if drift == "task":
        p.messages[-1]["tool_calls"][0]["function"]["arguments"] = '{"task":"else"}'
    if drift == "usage":
        p.usage = p.usage + Usage(prompt_tokens=1)
    if drift == "digest":
        other = agent.store.load(key + "-sub1")
        other.messages[0]["content"] = "other task"
        agent.store.save(other)
    if drift == "unlinked":
        p.execution = p.execution.model_copy(update={"child": None})
    if drift == "prompt":
        old = agent.registry.get("spawn_subagent")
        agent.registry._specs[old.name] = replace(old, child_prompt="other")
    agent.store.save(p)
    if drift == "unlinked":
        assert agent.resume(key).stop_reason == "needs_review"
    else:
        with pytest.raises(CheckpointError):
            agent.resume(key)
    assert len(model.requests) == 2 and agent.store.load(key) == p


@pytest.mark.parametrize("target", ["s1", "s1-sub1"])
def test_either_in_use_stops_resume(tmp_path, target):
    agent, key, model, _ = cut(tmp_path, "output_check")
    with agent.store.exclusive(target), pytest.raises(CheckpointError):
        agent.resume(key)
    assert len(model.requests) == 3
    assert agent.resume(key).answer == "parent"


def test_direct_finished_child_is_not_a_new_root(tmp_path):
    agent, key, model, _ = cut(tmp_path, "completed")
    assert agent.resume(key + "-sub1").stop_reason == "needs_review"
    assert len(model.requests) == 3


def test_exhaustion_at_spawn_starts_no_new_child_request(tmp_path):
    from harness.session import Budget

    agent, s, model, _ = task(tmp_path, budget=Budget(max_tool_calls=1))
    assert agent.run(s, "q").stop_reason == "budget_exceeded"
    assert len(model.requests) == 1
    assert agent.store.load(s.id).budget.used_tool_calls == 1


def test_approval_for_another_turn_cannot_authorize_resume(tmp_path):
    from harness.approval import ScriptedApproval
    from harness.policy import Policy, Rule

    def stop(s):
        return s.parent_id and s.execution.phase == "ready"

    agent, s, model, _ = task(tmp_path, stop)
    agent.dispatcher.approval = ScriptedApproval({"spawn_subagent": True})
    agent.dispatcher.policy = Policy([Rule("ask", risk="meta"), Rule("allow", risk="read")])
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    agent.store = SessionStore(agent.store.db_path)
    stored = agent.store.load(s.id)
    stored.approvals[-1]["turn"] += 1
    agent.store.save(stored)
    with pytest.raises(CheckpointError):
        agent.resume(s.id)
    assert len(model.requests) == 1


def test_repeated_interruptions_across_fresh_runners(tmp_path):
    agent, key, model, _ = cut(tmp_path, "ready")
    other, _, second, _ = task(
        tmp_path, lambda s: s.parent_id and s.execution.phase == "tools_done", replies=model.replies
    )
    with pytest.raises(Interrupted):
        other.resume(key)
    last, _, third, _ = task(tmp_path, replies=second.replies)
    assert last.resume(key).answer == "parent"
    assert sum(len(m.requests) for m in (model, second, third)) == 4
    assert last.store.load(key).budget.used_tokens == 440


def test_child_unknown_charge_survives_parent_result_commit(tmp_path):
    from harness.model import ModelError

    def stop(s):
        return not s.parent_id and s.execution.phase == "tools_done"

    agent, s, model, _ = task(
        tmp_path, stop, replies=[spawn(), ModelError("unknown"), text_reply("unsafe")]
    )
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    agent.store = SessionStore(agent.store.db_path)
    assert agent.resume(s.id).stop_reason == "needs_review"
    assert len(model.requests) == 2


@pytest.mark.parametrize("multi", [False, True])
def test_review_unknown_child_without_restarting(tmp_path, multi):
    from harness.model import ModelError

    child = ("spawn_subagent", '{"task":"sample"}')
    replies = [
        call_reply(child, child) if multi else call_reply(child),
        ModelError("amount unknown"),
        text_reply("should not run"),
        text_reply("unexpected"),
    ]
    agent, s, model, sink = task(tmp_path, replies=replies)
    result = agent.run(s, "q")
    assert result.stop_reason == "needs_review"
    assert agent.resume(s.id) == result
    assert sink.types().count("subagent_started") == 1
    assert len(model.requests) == 2
    parent = agent.store.load(s.id)
    assert parent.execution.unresolved and parent.budget.used_tokens == 110
    assert json.loads(parent.messages[-1]["content"])["error"]["code"] == "subagent_incomplete"


@pytest.mark.parametrize("reason", ["tools", "tokens"])
def test_exhausted_before_first_spawn(tmp_path, reason):
    from harness.session import Budget

    by_tools = reason == "tools"
    budget = Budget(max_tool_calls=1) if by_tools else Budget(max_session_tokens=110)
    replies = [
        call_reply(("ping", "{}"), ("spawn_subagent", '{"task":"b"}')) if by_tools else spawn()
    ]
    agent, s, model, sink = task(tmp_path, budget=budget, replies=replies)
    assert agent.run(s, "q").stop_reason == "budget_exceeded"
    parent = agent.store.load(s.id)
    assert parent.subagents_spawned == 0 and "subagent_started" not in sink.types()
    assert parent.budget.used_tool_calls == int(by_tools) and parent.budget.used_tokens == 110
    assert len(model.requests) == 1
    assert agent.resume(s.id).stop_reason == "budget_exceeded"


def test_confirmed_child_failure_returns_error_and_allows_parent(tmp_path):
    from harness.hooks import HookOutcome, HookRegistry

    def block_child(answer, session):
        return HookOutcome("block") if session.parent_id else HookOutcome()

    agent, s, model, _ = task(
        tmp_path, replies=[spawn(), text_reply("child"), text_reply("parent")]
    )
    agent.hooks = HookRegistry(before_output=[block_child])
    assert agent.run(s, "q").answer == "parent"
    assert len(model.requests) == 3
    assert json.loads(s.messages[2]["content"])["error"]["code"] == "subagent_incomplete"
    assert agent.store.load(s.id).budget.used_tokens == 330
