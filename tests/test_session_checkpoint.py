"""显式保存 Session 后的回归。使用临时 SQLite 和合成用量，不调用模型。"""

import json
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import asdict, fields
from pathlib import Path

import pytest

from eval.runner_case import replay_session
from harness.budget_probe import remaining
from harness.checkpoint import BudgetState, Checkpoint, CheckpointError, SessionHistory
from harness.contracts import ModelReply, ToolCall, ToolResult, Usage
from harness.session import Budget, Session, SessionStore
from harness.subagent import child_session


@pytest.fixture
def store(tmp_path):
    return SessionStore(tmp_path / "sessions.db")


def test_persistence_contract_covers_every_dataclass_field():
    # 新增字段时，即使它的默认值让普通回读测试通过，也要显式处理保存规则。
    history = {field.name for field in fields(SessionHistory)}
    assert {field.name for field in fields(Session)} == history | Checkpoint.model_fields.keys()
    assert {field.name for field in fields(Budget)} == BudgetState.model_fields.keys()


def example():
    session = Session(
        id="case",
        profile="constrained",
        parent_id="parent",
        turn=4,
        enabled_tools=frozenset({"export_report"}),
        plan=[{"status": "pending", "text": "sample"}],
        budget=Budget(max_session_tokens=21_000),
        usage=Usage(prompt_tokens=13_500, completion_tokens=500),
    )
    session.budget.charge(tokens=14_000, tool_calls=6)
    session.append_user("测试问题")
    call = ToolCall("sample-call", "export_report", "{}")
    session.append_assistant(ModelReply(text="", tool_calls=(call,), reasoning="准备报告"))
    return session


def test_budget_round_trip_keeps_remaining_tokens_and_tool_calls(store):
    original = example()
    store.save(original)
    loaded = SessionStore(store.db_path).load(original.id)
    assert remaining(loaded) == (7_000, 24)
    assert loaded.budget.used_tool_calls == 6
    assert loaded.budget.max_turns - loaded.turn == 11
    assert asdict(loaded) == asdict(original)
    loaded.budget.charge(tokens=7_000)
    store.save(loaded)
    assert store.load(original.id).budget.exceeded()


def test_full_session_and_custom_limits(store):
    session = example()
    session.append_tool("sample-call", ToolResult.success({"result": "完成"}))
    session.event_seq = 35
    session.budget.max_turns = 9
    session.budget.max_tool_calls = 13
    session.budget.context_budget_tokens = 8_192
    session.snapshot_sha = "sha"
    session.prompt_version = "v1"
    session.usage = Usage(13_500, 500, 8_000)
    session.invalid_streaks = {"todo_update": 2, "query_financials": 0}
    session.rounds_since_plan_update = 2
    session.output_revisions = 1
    session.context_baseline = (3_091, 2)
    session.compactions = 3
    session.subagents_spawned = 2
    session.approvals = [
        dict(
            tool_call_id="sample-call",
            tool="export_report",
            approved=True,
            approver="tester",
            note="一次",
            reason="测试",
        )
    ]
    store.save(session, status="stopped", stop_reason="model_error")
    restored = store.load(session.id)
    assert asdict(restored) == asdict(session)
    assert restored.context_baseline == (3_091, 2)
    assert restored.next_seq() == 36
    assert child_session(restored, frozenset(), "v1").id == "case-sub3"
    assert (restored.status, restored.stop_reason) == ("stopped", "model_error")
    store.save(restored)
    assert asdict(store.load(session.id)) == asdict(restored)


def test_parent_snapshot_and_shared_charge(store):
    parent = Session("root", "test", budget=Budget(max_session_tokens=21_000))
    parent.budget.charge(tokens=12_000, tool_calls=4)
    child = child_session(parent, frozenset(), "child-prompt")
    child.budget.charge(tokens=2_000, tool_calls=2)
    store.save(child)
    detached = store.load(child.id)
    assert remaining(detached) == (7_000, 24)
    assert asdict(detached.budget) == asdict(child.budget)
    store.save(parent)
    restored = store.load(parent.id)
    linked = store.load(child.id, parent=restored)
    assert linked.budget.parent is restored.budget
    assert remaining(linked) == (7_000, 24)
    linked.budget.charge(tokens=7_000, tool_calls=1)
    assert restored.budget.used_tokens == 21_000
    assert restored.budget.used_tool_calls == 7
    assert linked.budget.exceeded()
    assert remaining(detached) == (7_000, 24)
    assert remaining(store.load(parent.id)) == (7_000, 24)


@pytest.mark.parametrize(("tokens", "calls"), [(21_000, 6), (22_000, 6), (3, 30), (3, 31)])
def test_overspend_is_never_clamped_or_forgiven(store, tokens, calls):
    session = example()
    session.budget.used_tokens, session.budget.used_tool_calls = tokens, calls
    store.save(session)
    restored = store.load(session.id)
    assert restored.budget.exceeded()
    assert remaining(restored) == (21_000 - tokens, 30 - calls)


def test_save_replaces_all_current_fields_without_stale_approvals(store):
    session = example()
    decision = dict(
        tool_call_id="sample-call",
        tool="export_report",
        approved=True,
        approver="tester",
        note="",
        reason="测试",
    )
    session.approvals = [decision, dict(decision, approved=False)]
    store.save(session)
    assert store.load(session.id).approvals == session.approvals
    session.approvals.clear()
    session.parent_id = None
    session.profile = "other"
    session.snapshot_sha = "changed"
    session.prompt_version = "v2"
    session.enabled_tools = frozenset()
    session.messages.clear()
    session.budget.charge(tokens=1)
    store.save(session)
    assert asdict(store.load(session.id)) == asdict(session)
    with closing(sqlite3.connect(store.db_path)) as con:
        assert con.execute("SELECT count(*) FROM approvals").fetchone()[0] == 0


def test_reopen_in_a_fresh_interpreter(store):
    session = example()
    store.save(session)
    code = """
import json, sys
from dataclasses import asdict
from pathlib import Path
from harness.session import SessionStore
from harness.budget_probe import remaining
store = SessionStore(Path(sys.argv[1]))
s = store.load("case")
assert remaining(s) == (7_000, 24)
s.budget.charge(tokens=500, tool_calls=1)
s.next_seq()
store.save(s)
print(json.dumps(asdict(s.budget)))
"""
    output = subprocess.check_output(
        [sys.executable, "-B", "-c", code, str(store.db_path)],
        cwd=Path(__file__).resolve().parents[1],
    )
    session.budget.charge(tokens=500, tool_calls=1)
    session.next_seq()
    assert json.loads(output) == asdict(session.budget)
    assert asdict(store.load("case")) == asdict(session)


def test_legacy_is_history_only_and_replay_uses_its_own_receipts(store):
    session = example()
    session.parent_id = None
    store.save(session)
    with closing(sqlite3.connect(store.db_path)) as con, con:
        con.execute("DROP TABLE session_checkpoints")
    upgraded = SessionStore(store.db_path)
    record = upgraded.history(session.id)
    assert record.messages == session.messages
    assert record.usage == session.usage
    assert not hasattr(record, "budget")
    with pytest.raises(CheckpointError, match="history"):
        upgraded.load(session.id)
    trace = [{"session_id": session.id, "type": "tool_finished"}] * 6
    replay = replay_session(upgraded, session.id, 21_000, trace)
    assert remaining(replay) == (7_000, 24)
    with pytest.raises(ValueError, match="不匹配"):
        replay_session(upgraded, session.id, 21_000, [{"session_id": "unrelated"}])
    with pytest.raises(ValueError, match="不匹配"):
        replay_session(upgraded, session.id, 21_000, [*trace, {"session_id": "unrelated"}])
    upgraded.save(Session("new", "test"))
    assert upgraded.load("new").id == "new"
    with pytest.raises(CheckpointError):
        upgraded.load(session.id)


def test_parent_binding_rejects_wrong_id_or_different_balance(store):
    parent = Session("parent", "test")
    child = child_session(parent, frozenset(), "v1")
    store.save(child)
    with pytest.raises(CheckpointError, match="父会话"):
        store.load(child.id, parent=Session("other", "test"))
    parent.budget.charge(tokens=1)
    with pytest.raises(CheckpointError, match="父会话"):
        store.load(child.id, parent=parent)


def test_rollback_preserves_prior_snapshot_on_last_write_failure(store):
    session = example()
    store.save(session)
    with closing(sqlite3.connect(store.db_path)) as con, con:
        con.execute(
            "CREATE TRIGGER fail_save BEFORE INSERT ON session_checkpoints "
            "BEGIN SELECT RAISE(ABORT, 'simulated failure'); END"
        )
    session.append_user("这条消息不能部分提交")
    session.budget.charge(tokens=1500)
    session.turn += 1
    with pytest.raises(sqlite3.IntegrityError, match="simulated failure"):
        store.save(session, status="completed", stop_reason="completed")
    assert session.status == "running"
    assert asdict(store.load(session.id)) == asdict(example())


@pytest.mark.parametrize(
    "sql",
    [
        "UPDATE session_checkpoints SET version = 99",
        "UPDATE session_checkpoints SET payload = '{}'",
        "UPDATE sessions SET turn = 0",
        "DELETE FROM messages WHERE seq = 0",
        "DELETE FROM session_checkpoints",
    ],
)
def test_inconsistent_or_unknown_checkpoints_are_rejected(store, sql):
    store.save(example())
    with closing(sqlite3.connect(store.db_path)) as con, con:
        con.execute(sql)
    with pytest.raises(CheckpointError):
        store.load("case")


@pytest.mark.parametrize("value", [-1, True, "14000", None])
def test_invalid_counter_cannot_replace_a_valid_snapshot(store, value):
    session = example()
    store.save(session)
    session.budget.used_tokens = value
    with pytest.raises(ValueError):
        store.save(session)
    assert remaining(store.load("case")) == (7_000, 24)


def test_missing_budget_field_must_not_be_defaulted():
    state = Checkpoint.model_validate(example()).model_dump(mode="json")
    del state["budget"]["used_tokens"]
    with pytest.raises(ValueError, match="used_tokens"):
        Checkpoint.model_validate_json(json.dumps(state))
