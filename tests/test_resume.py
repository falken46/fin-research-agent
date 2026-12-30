"""新进程从已确认的操作边界继续，不能把在途请求当成失败重发。"""

import subprocess
import sys

import pytest

from harness.checkpoint import CheckpointError
from harness.events import JsonlTrace
from harness.session import SessionStore
from tests.fakes import text_reply
from tests.test_loop_checkpoint import Interrupted, setup_agent, twice


def interrupted(tmp_path, phase, completed=0):
    def cut(s):
        return s.execution.phase == phase and s.execution.completed_tools == completed

    agent, session, model, sink = setup_agent(tmp_path, twice(), stop=cut)
    with pytest.raises(Interrupted):
        agent.run(session, "q")
    agent.store = SessionStore(agent.store.db_path)
    return agent, model, sink


@pytest.mark.parametrize(
    ("phase", "count"),
    [
        ("ready", 0),
        ("tools_pending", 0),
        ("tools_pending", 1),
        ("tools_done", 2),
        ("output_check", 0),
        ("output_ready", 0),
        ("completed", 0),
    ],
)
def test_resume_once(tmp_path, phase, count):
    agent, model, sink = interrupted(tmp_path, phase, count)
    result = agent.resume("s1")
    after = agent.store.load("s1")
    assert result.answer == "ok" and result.succeeded
    assert after.turn == 2 and after.budget.used_tokens == 220
    assert after.budget.used_tool_calls == 2
    assert [m["tool_call_id"] for m in after.messages if m["role"] == "tool"] == [
        "call_0",
        "call_1",
    ]
    assert agent.resume("s1") == result
    assert agent.store.load("s1") == after
    assert len(model.requests) == 2 and sink.types().count("session_start") <= 1
    assert sink.types().count("tool_finished") == 2


@pytest.mark.parametrize("phase", ["model_pending", "tool_pending"])
def test_never_replay_uncertain_work(tmp_path, phase):
    agent, model, sink = interrupted(tmp_path, phase)
    before = agent.store.load("s1")
    calls = len(model.requests)
    assert agent.resume("s1").stop_reason == "needs_review"
    assert agent.store.load("s1") == before and len(model.requests) == calls
    assert "tool_started" not in sink.types()


def test_lock_also_blocks_second_process(tmp_path):
    agent, model, _ = interrupted(tmp_path, "ready")
    store = agent.store
    with store.exclusive("s1"):
        with pytest.raises(CheckpointError, match="占用"):
            agent.resume("s1")
        with store.exclusive("other"):
            cmd = "from harness.session import SessionStore;from pathlib import Path;import sys\n"
            cmd += "with SessionStore(Path(sys.argv[1])).exclusive('s1'): print('bad')"
            r = subprocess.run(
                [sys.executable, "-B", "-c", cmd, str(store.db_path)],
                capture_output=True,
                timeout=30,
            )
            assert r.returncode and b"CheckpointError" in r.stderr
    assert not model.requests
    assert agent.resume("s1").succeeded


def test_drift_and_missing_version_are_rejected(tmp_path):
    agent, model, _ = interrupted(tmp_path, "ready")
    old = agent.system_prompt
    agent.system_prompt += "!"
    with pytest.raises(CheckpointError):
        agent.resume("s1")
    agent.system_prompt = old
    session = agent.store.load("s1")
    session.execution = session.execution.model_copy(update={"runtime_key": None})
    agent.store.save(session)
    assert agent.resume("s1").stop_reason == "needs_review"
    assert not model.requests


def test_respects_zero_budget(tmp_path):
    agent, model, _ = interrupted(tmp_path, "ready")
    session = agent.store.load("s1")
    session.budget.used_tokens = session.budget.max_session_tokens
    agent.store.save(session)
    assert agent.resume("s1").stop_reason == "budget_exceeded"
    assert not model.requests


def test_repeated_reviews_have_unique_trace_positions(tmp_path):
    import json

    agent, _, _ = interrupted(tmp_path, "model_pending")
    agent.events = JsonlTrace(tmp_path)
    for _ in range(2):
        assert agent.resume("s1").stop_reason == "needs_review"
    records = [json.loads(x) for x in agent.events.path_of("s1").read_text("utf8").splitlines()]
    assert len({r["seq"] for r in records}) == len(records) > 1
    assert records[-1]["payload"]["remaining_tokens"] == 200000
    assert "q" not in records[-1]["payload"].values()


def test_cli_inspect_then_resume_real_bundle(tmp_path, monkeypatch, capsys):
    import cli
    from domain.assembly import build, new_session
    from tests.fakes import ScriptedModel
    from tests.test_loop_checkpoint import RecordingStore

    model = ScriptedModel([text_reply("ok")])
    guards = ("final_check", "return_promise", "number_trace")
    bundle = build(model=model, runtime_dir=tmp_path, approval=cli.CliApproval(), guards=guards)
    session = new_session(bundle)
    bundle.agent.store = RecordingStore(
        tmp_path / "sessions.db", lambda s: s.execution.phase == "ready"
    )
    with pytest.raises(Interrupted):
        bundle.agent.run(session, "q")
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path)
    assert cli.main(["resume", session.id, "--inspect"]) == 0 and not model.requests
    assert cli.main(["resume", "missing"]) == 1
    monkeypatch.setattr(cli, "build", lambda *a, **kw: build(*a, model=model, **kw))
    assert cli.main(["resume", session.id]) == 0
    assert cli.main(["resume", session.id]) == 0 and len(model.requests) == 1
    assert cli.trace(session.id, tmp_path) == 0
    assert "恢复结果" in capsys.readouterr().out


@pytest.mark.parametrize("arm", "ABCD")
def test_policy_continuity(tmp_path, arm):
    from harness.budget_policy import BudgetPolicy
    from harness.budget_probe import BudgetProbe
    from harness.budget_stages import StagedPolicy
    from tests.test_loop import build

    policy = (StagedPolicy if arm in "CD" else BudgetPolicy)(arm, "submit", "sandbox")

    def configure(a):
        a.budget_policy = policy
        a.budget_probe = BudgetProbe(closing_tool="submit")

    original, s, m, _ = build(twice())
    configure(original)
    expected = original.run(s, "q")
    agent, session, model, sink = setup_agent(
        tmp_path,
        twice(),
        stop=lambda v: v.execution.phase == "tools_pending" and v.execution.completed_tools == 1,
    )
    configure(agent)
    with pytest.raises(Interrupted):
        agent.run(session, "q")
    agent.store = SessionStore(agent.store.db_path)
    assert agent.resume("s1") == expected
    after = agent.store.load("s1")
    assert model.requests == m.requests and after.messages == s.messages
    assert after.budget == s.budget and after.usage == s.usage


@pytest.mark.parametrize("which", ["permission", "snapshot", "hooks", "tools"])
def test_environment_drift_before_tool(tmp_path, which):
    from harness.hooks import HookRegistry
    from harness.policy import Policy, Rule

    agent, model, sink = interrupted(tmp_path, "tools_pending")
    if which == "permission":
        agent.dispatcher.policy = Policy([Rule("deny", tool="ping")])
    elif which == "snapshot":
        agent.dispatcher.config["snapshot_sha"] = "new"
    elif which == "hooks":
        agent.hooks = HookRegistry(before_output=[lambda *args: None])
    else:
        from harness.tools import Registry

        agent.registry = Registry()
    with pytest.raises(CheckpointError, match="配置"):
        agent.resume("s1")
    assert len(model.requests) == 1 and "tool_started" not in sink.types()
    assert agent.store.load("s1").execution.completed_tools == 0


def test_crash_while_resuming_never_replays_inflight_tool(tmp_path):
    from tests.test_loop_checkpoint import RecordingStore

    agent, model, sink = interrupted(tmp_path, "tools_pending", 1)
    agent.store = RecordingStore(agent.store.db_path, lambda s: s.execution.phase == "tool_pending")
    with pytest.raises(Interrupted):
        agent.resume("s1")
    assert agent.store.load("s1").budget.used_tool_calls == 2
    assert agent.resume("s1").stop_reason == "needs_review"
    assert sink.types().count("tool_started") == 1 and len(model.requests) == 1


@pytest.mark.parametrize("field", ["max_tool_calls", "max_session_tokens", "max_turns"])
def test_resume_exhaustion_does_not_start_new_turn(tmp_path, field):
    agent, session, model, _ = setup_agent(
        tmp_path, twice(), stop=lambda s: s.execution.phase == "ready"
    )
    setattr(session.budget, field, 0)
    with pytest.raises(Interrupted):
        agent.run(session, "q")
    agent.store = SessionStore(agent.store.db_path)
    expected = "max_turns" if field == "max_turns" else "budget_exceeded"
    assert agent.resume("s1").stop_reason == expected
    assert not model.requests and agent.store.load("s1").turn == 0


def test_pending_batch_at_tool_limit(tmp_path):
    agent, session, model, sink = setup_agent(
        tmp_path,
        twice(),
        stop=lambda s: s.execution.phase == "tools_pending" and s.execution.completed_tools == 1,
    )
    session.budget.max_tool_calls = 1
    with pytest.raises(Interrupted):
        agent.run(session, "q")
    assert agent.resume("s1").stop_reason == "budget_exceeded"
    assert agent.store.load("s1").budget.used_tool_calls == 1
    assert len(model.requests) == 1 and sink.types().count("tool_started") == 1


def test_malformed_trace_blocks_resume(tmp_path):
    agent, model, _ = interrupted(tmp_path, "ready")
    agent.events = JsonlTrace(tmp_path)
    agent.events.path_of("s1").write_text('{"seq":', encoding="utf8")
    with pytest.raises(CheckpointError, match="轨迹"):
        agent.resume("s1")
    assert not model.requests


def test_child_needs_linked_reconciliation(tmp_path):
    from harness.session import Budget

    agent, s, model, _ = setup_agent(tmp_path, twice(), stop=lambda s: True)
    s.parent_id = "p1"
    s.budget.parent = Budget()
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    assert agent.resume("s1").stop_reason == "needs_review"
    assert not model.requests
