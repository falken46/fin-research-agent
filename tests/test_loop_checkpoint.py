"""主循环检查点。只用脚本模型与临时 SQLite，随时中断并从新连接读回。"""

import json
from dataclasses import asdict

import pytest
from pydantic import ValidationError

from harness.budget_policy import BudgetPolicy
from harness.budget_probe import BudgetProbe
from harness.checkpoint import CheckpointError, CheckpointV1, checksum
from harness.context import ContextManager
from harness.contracts import ModelReply, ToolResult
from harness.db import connect
from harness.execution import Execution
from harness.hooks import HookOutcome, HookRegistry
from harness.model import ModelError
from harness.policy import Policy, Rule
from harness.progress import LoopProgress
from harness.session import Session, SessionStore
from harness.subagent import register_subagent_tool
from tests.fakes import ScriptedModel, call_reply, text_reply
from tests.test_context import rounds
from tests.test_loop import build


class Interrupted(BaseException):
    """模拟进程停止，绕过工具异常、模型错误等业务处理。"""


class RecordingStore(SessionStore):
    def __init__(self, path, stop=None):
        super().__init__(path)
        self.stop = stop
        self.saved = []

    def save(self, session, *args, **kwargs):
        super().save(session, *args, **kwargs)
        fresh = SessionStore(self.db_path).load(session.id)
        assert asdict(fresh) == asdict(session)
        self.saved.append(fresh)
        if self.stop and self.stop(fresh):
            raise Interrupted


def setup_agent(tmp_path, replies, stop=None):
    agent, session, model, sink = build(replies)
    agent.store = RecordingStore(tmp_path / "test.db", stop)
    return agent, session, model, sink


def twice():
    return [call_reply(("ping", "{}"), ("ping", "{}")), text_reply("ok")]


def test_automatic_boundaries_preserve_normal_results_and_model_input(tmp_path):
    original, old, old_model, old_sink = build(twice())
    agent, session, model, sink = setup_agent(tmp_path, twice())
    assert original.run(old, "q") == agent.run(session, "q")
    assert model.requests == old_model.requests
    assert sink.types() == old_sink.types()
    assert (session.budget, session.usage, session.messages) == (
        old.budget,
        old.usage,
        old.messages,
    )
    states = agent.store.saved
    assert [s.execution.phase for s in states] == [
        "ready",
        "model_pending",
        "tools_pending",
        "tool_pending",
        "tools_pending",
        "tool_pending",
        "tools_done",
        "ready",
        "model_pending",
        "output_check",
        "output_ready",
        "completed",
    ]
    assert [s.budget.used_tool_calls for s in states[2:7]] == [0, 1, 1, 2, 2]
    assert [s.execution.completed_tools for s in states[2:7]] == [0, 0, 1, 1, 2]
    assert states[-1].event_seq == len(sink.events)
    assert states[-1].stop_reason == "completed"


@pytest.mark.parametrize(
    ("phase", "completed", "action", "charged"),
    [
        ("tools_pending", 0, "dispatch_tool", 0),
        ("tool_pending", 0, "review", 1),
        ("tools_pending", 1, "dispatch_tool", 1),
        ("tool_pending", 1, "review", 2),
        ("tools_done", 2, "finish_round", 2),
    ],
)
def test_interruption_inside_a_batch(tmp_path, phase, completed, action, charged):
    def stop(s):
        return s.execution.phase == phase and s.execution.completed_tools == completed

    agent, session, model, sink = setup_agent(tmp_path, twice(), stop)
    with pytest.raises(Interrupted):
        agent.run(session, "q")
    restored = agent.store.load(session.id)
    assert (restored.turn, restored.budget.used_tokens) == (1, 110)
    assert restored.budget.used_tool_calls == charged
    assert restored.execution.pending_ids == ("call_0", "call_1")[completed:]
    assert restored.execution.next_action == action
    assert sink.types().count("tool_finished") == completed
    assert restored.messages[1]["tool_calls"][0]["function"]["arguments"] == "{}"
    with pytest.raises(CheckpointError):
        agent.run(restored, "q")
    assert len(model.requests) == 1
    assert sink.types().count("session_start") == 1


def test_in_flight_model_call_is_not_a_zero_cost_receipt(tmp_path):
    agent, session, model, _ = setup_agent(tmp_path, [ModelError("test")])
    assert agent.run(session, "q").stop_reason == "model_error"
    restored = agent.store.load(session.id)
    assert restored.execution.phase == "stopped"
    assert restored.execution.next_action == "review"
    assert restored.execution.unresolved == ("model:1",)
    assert len(model.requests) == 1


def test_pending_approval_keeps_arguments_without_executing(tmp_path):
    agent, session, _, sink = setup_agent(tmp_path, twice())
    agent.dispatcher.policy = Policy([Rule("ask", risk="read")])

    class Approver:
        def request(self, req):
            raise Interrupted

    agent.dispatcher.approval = Approver()
    with pytest.raises(Interrupted):
        agent.run(session, "q")
    saved = agent.store.load(session.id)
    assert saved.status == "waiting_approval"
    assert saved.execution.next_action == "await_approval"
    assert saved.execution.current_tool_id == "call_0"
    assert saved.approvals == []
    assert saved.budget.used_tool_calls == 1
    assert "tool_started" not in sink.types()


def test_invalid_transition_does_not_replace_last_good_state(tmp_path):
    agent, session, _, _ = setup_agent(tmp_path, [])
    progress = LoopProgress(session, agent.store, None, False)
    progress.save("ready")
    with pytest.raises(CheckpointError, match="非法执行顺序"):
        progress.save("completed", reason="completed", answer="unchecked")
    assert agent.store.load(session.id).execution.phase == "ready"


def test_missing_usage_cannot_be_treated_as_a_confirmed_free_response(tmp_path):
    agent, session, _, _ = setup_agent(tmp_path, [ModelReply(text="response")])
    agent.run(session, "q")
    assert agent.store.load(session.id).execution.unresolved == ("model:1",)


def test_last_turn_cannot_advertise_a_new_revision(tmp_path):
    agent, session, model, _ = setup_agent(tmp_path, [text_reply("draft")])
    session.budget.max_turns = 1
    agent.hooks = HookRegistry(before_output=[lambda text, s: HookOutcome("revise", "fix")])
    assert agent.run(session, "q").stop_reason == "max_turns"
    assert len(model.requests) == 1
    assert "revising" not in {s.execution.phase for s in agent.store.saved}
    assert agent.store.load(session.id).execution.next_action == "stop"


def test_revision_is_saved_before_the_next_request(tmp_path):
    agent, session, model, _ = setup_agent(tmp_path, [text_reply("draft"), text_reply("ok")])
    agent.hooks = HookRegistry(
        before_output=[
            lambda text, s: (
                HookOutcome("revise", "fix", details={"final_check": {}})
                if text == "draft"
                else HookOutcome(replacement="checked")
            )
        ]
    )
    result = agent.run(session, "q")
    states = {s.execution.phase: s for s in agent.store.saved}
    revising = states["revising"]
    assert revising.output_revisions == 1 and revising.execution.answer_only
    assert revising.messages[-1]["content"] == "<revision_request>fix</revision_request>"
    assert states["model_pending"].execution.revising
    assert model.requests[1]["tools"] == []
    assert states["completed"].execution.final_answer == result.answer == "checked"


def test_blocked_output_does_not_become_a_deliverable(tmp_path):
    agent, session, _, _ = setup_agent(tmp_path, [text_reply("draft")])
    agent.hooks = HookRegistry(before_output=[lambda text, s: HookOutcome("block")])
    assert agent.run(session, "q").stop_reason == "output_blocked"
    assert all(s.execution.final_answer is None for s in agent.store.saved)
    assert agent.store.load(session.id).execution.next_action == "stop"


@pytest.mark.parametrize("failed", [False, True])
def test_summary_has_a_separate_charge_and_request_boundary(tmp_path, failed):
    agent, session, _, sink = setup_agent(tmp_path, [text_reply("ok")])
    session.budget.context_budget_tokens = 500
    session.append_user("old")
    session.messages.extend(rounds(8))
    summary = ModelError("unknown usage") if failed else text_reply("digest")
    agent.context = ContextManager(ScriptedModel([summary]), sink)
    agent.run(session, "more")
    states = {s.execution.phase: s for s in agent.store.saved}
    assert states["summary_pending"].execution.next_action == "review"
    done = states["summary_done"]
    assert done.execution.compacted and done.compactions == 1
    assert done.budget.used_tokens == (0 if failed else 110)
    assert done.execution.next_action == ("review" if failed else "prepare_request")
    assert states["completed"].budget.used_tokens == (110 if failed else 220)


@pytest.mark.parametrize("approval", [False, True])
def test_approval_saved_before_handler_and_not_reused(tmp_path, approval):
    from harness.approval import ScriptedApproval

    agent, session, _, sink = setup_agent(
        tmp_path, [call_reply(("ping", "{}")), text_reply("done")]
    )
    agent.dispatcher.policy = Policy([Rule("ask", risk="read")])
    agent.dispatcher.approval = ScriptedApproval({"ping": approval})
    agent.run(session, "q")
    states = agent.store.saved
    waiting = next(i for i, s in enumerate(states) if s.status == "waiting_approval")
    assert not states[waiting].approvals
    assert states[waiting + 1].approvals[0]["approved"] is approval
    assert states[waiting + 1].execution.next_action == "review"
    assert sink.types().count("tool_started") == int(approval)
    assert agent.dispatcher._approval_checkpoint is None


def test_budget_submission_and_refused_tool_are_distinct(tmp_path):
    agent, session, model, sink = setup_agent(tmp_path, twice())
    agent.budget_policy = BudgetPolicy("C", "ping", "sandbox")
    agent.budget_probe = BudgetProbe(closing_tool="ping")
    result = agent.run(session, "q", pause_on_submit=True)
    assert result.stop_reason == "submitted" and len(model.requests) == 1
    assert sink.types().count("tool_started") == 1
    saved = next(s for s in agent.store.saved if s.execution.phase == "tools_done")
    assert saved.execution.completed_tools == 2 and saved.budget.used_tool_calls == 1
    assert (
        saved.execution.arm == "C" and saved.execution.submitted and saved.execution.pause_on_submit
    )
    assert saved.execution.closing_base == 110
    assert json.loads(saved.messages[-1]["content"])["error"]["code"] == "blocked_by_hook"
    assert agent.store.load(session.id).stop_reason == "submitted"


@pytest.mark.parametrize("code", ["timeout", "tool_error"])
def test_ambiguous_tool_failure_requires_review(tmp_path, monkeypatch, code):
    agent, session, model, _ = setup_agent(tmp_path, [call_reply(("ping", "{}")), text_reply("ok")])
    agent.budget_policy = BudgetPolicy("D", "submit", "ping")
    monkeypatch.setattr(
        agent.dispatcher, "execute", lambda *args: ToolResult.failure(code, "unknown")
    )
    agent.run(session, "q")
    state = next(s.execution for s in agent.store.saved if s.execution.phase == "tools_done")
    assert state.retry is (code == "timeout")
    assert state.unresolved == ("tool:1:call_0",)
    assert state.next_action == "review"
    assert len(model.requests) == 2
    assert agent.store.load(session.id).execution.next_action == "review"


@pytest.mark.parametrize("phase", ["model_pending", "tool_pending", "tools_done"])
def test_failed_write_halts_before_later_external_actions(tmp_path, phase):
    agent, session, model, sink = setup_agent(
        tmp_path, [call_reply(("ping", "{}")), text_reply("ok")]
    )
    original = agent.store.save

    def fail(s, **kwargs):
        if s.execution.phase == phase:
            raise OSError("simulated disk full")
        original(s, **kwargs)

    agent.store.save = fail
    with pytest.raises(CheckpointError, match=phase):
        agent.run(session, "q")
    assert len(model.requests) == int(phase != "model_pending")
    assert sink.types().count("tool_started") == int(phase == "tools_done")
    restored = agent.store.load(session.id)
    assert (
        restored.execution.phase
        == {
            "model_pending": "ready",
            "tool_pending": "tools_pending",
            "tools_done": "tool_pending",
        }[phase]
    )


def test_same_id_cannot_overwrite_committed_work(tmp_path):
    agent, session, model, sink = setup_agent(tmp_path, [text_reply("safe")])
    agent.run(session, "q")
    original = agent.store.load(session.id)
    with pytest.raises(CheckpointError):
        agent.run(Session(session.id, session.profile), "new")
    assert agent.store.load(session.id) == original
    assert len(model.requests) == 1 and sink.types().count("session_start") == 1


def test_child_storage_failure_is_not_handled_as_tool_error(tmp_path):
    agent, session, model, _ = setup_agent(
        tmp_path, [call_reply(("spawn_subagent", '{"task":"sample"}')), text_reply("child")]
    )
    session.enabled_tools = frozenset({"spawn_subagent"})
    register_subagent_tool(agent.registry, agent, "child prompt")
    original = agent.store.save

    def fail(s, **kwargs):
        if s.parent_id and s.execution.phase == "model_pending":
            raise OSError("simulated child failure")
        original(s, **kwargs)

    agent.store.save = fail
    with pytest.raises(CheckpointError):
        agent.run(session, "q")
    assert len(model.requests) == 1
    assert agent.store.load(session.id).execution.phase == "tool_pending"
    assert agent.store.load(session.id + "-sub1").execution.phase == "ready"


def test_child_and_parent_are_checkpointed_separately(tmp_path):
    agent, session, model, _ = setup_agent(
        tmp_path,
        [
            call_reply(("spawn_subagent", '{"task":"sample"}')),
            text_reply("child"),
            text_reply("main"),
        ],
    )
    session.enabled_tools = frozenset({"spawn_subagent"})
    register_subagent_tool(agent.registry, agent, "child prompt")
    agent.run(session, "q")
    parent = agent.store.load(session.id)
    child = agent.store.load(session.id + "-sub1")
    assert parent.budget.used_tokens == 330 and child.budget.used_tokens == 110
    assert child.budget.parent.used_tokens == 220 and len(model.requests) == 3
    assert parent.execution.final_answer == "main" and child.execution.final_answer == "child"
    assert any(s.id == parent.id and s.execution.phase == "tool_pending" for s in agent.store.saved)


def test_rejects_mixed_queue_and_invalid_progress(tmp_path):
    agent, session, _, _ = setup_agent(tmp_path, twice())
    agent.run(session, "q")
    state = next(s for s in agent.store.saved if s.execution.completed_tools == 1)
    state.messages[-1]["tool_call_id"] = "different"
    with pytest.raises(ValueError, match="顺序"):
        agent.store.save(state)
    assert agent.store.load(session.id).execution.phase == "completed"
    with pytest.raises(ValidationError):
        Execution(phase="tools_done", turn=1, tool_ids=("id",), completed_tools=0)
    with pytest.raises(ValidationError):
        Execution(phase="tools_pending", turn=1, tool_ids=("same", "same"))
    with pytest.raises(ValidationError):
        Execution(phase="model_pending", turn=1, final_answer="unchecked")


def test_v1_budget_readable_without_inventing_execution_stage(tmp_path):
    store = SessionStore(tmp_path / "compat.db")
    s = Session("old", "test", turn=4)
    s.budget.max_session_tokens = 21000
    s.budget.charge(tokens=14000, tool_calls=6)
    s.append_user("old question")
    store.save(s)
    with connect(store.db_path) as con:
        row = con.execute(
            "SELECT id, parent_id, profile, snapshot_sha, prompt_version, plan, "
            "enabled_tools, turn, usage, status, stop_reason FROM sessions"
        ).fetchone()
        messages = con.execute("SELECT * FROM messages ORDER BY seq").fetchall()
        payload = CheckpointV1.model_validate(s).model_dump_json()
        digest = checksum(row, messages, [], payload, version=1)
        con.execute(
            "UPDATE session_checkpoints SET version=1,payload=?,checksum=?", (payload, digest)
        )
    restored = store.load(s.id)
    assert restored.budget == s.budget and restored.messages == s.messages
    assert restored.execution.phase == "untracked"
    assert restored.execution.next_action == "review"
    agent, _, model, _ = build([text_reply("unexpected")])
    with pytest.raises(CheckpointError):
        agent.run(restored, "q")
    assert not model.requests
