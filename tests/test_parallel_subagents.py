"""同轮多个独立子任务。离线模型按任务路由，避免线程抢占队列中的回答。"""

import json
import sqlite3
import threading
import time
from dataclasses import replace

import pytest

from harness.checkpoint import CheckpointError
from harness.contracts import ToolResult, Usage
from harness.family_store import FamilyStore
from harness.model import ModelError
from harness.session import Budget, SessionStore
from harness.subagent import register_subagent_tool
from harness.tools import NoArgs, ToolSpec
from tests.fakes import call_reply, text_reply
from tests.test_loop import build


class RouteModel:
    def __init__(self, n, gate=None, delay=0.0):
        self.n = n
        self.gate = gate
        self.delay = delay
        self.lock = threading.Lock()
        self.active = self.peak = 0
        self.calls = []
        self.writes = []
        self.fail = None
        self.over = None
        self.finish_order = []
        self.with_tools = True

    def complete(self, *, system, messages, tools):
        name = messages[0]["content"]
        first = len(messages) == 1
        with self.lock:
            self.calls.append((name, first))
        if name == "root":
            if first:
                return call_reply(
                    *[("spawn_subagent", json.dumps({"task": f"task{i}"})) for i in range(self.n)]
                )
            answers = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            return text_reply(
                ",".join(r["data"]["summary"] if r["ok"] else "failed" for r in answers)
            )
        with self.lock:
            self.active += 1
            self.peak = max(self.peak, self.active)
        try:
            if first and self.gate:
                self.gate.wait(timeout=10)
            if self.delay:
                time.sleep(self.delay)
            if name == self.fail:
                raise ModelError("unknown cost")
            if name == self.over:
                return replace(text_reply("too much"), usage=Usage(50000, 10))
            if first and self.with_tools:
                return call_reply(("observe", "{}"))
            self.finish_order.append(name)
            return text_reply(name)
        finally:
            with self.lock:
                self.active -= 1


def build_family(path, *, n=2, width=2, budget=None, model=None, store_cls=SessionStore):
    model = model or RouteModel(n)
    agent, s, _, sink = build(
        [],
        enabled=("spawn_subagent", "observe", "export_report"),
        budget=budget or Budget(max_session_tokens=21000, max_tool_calls=16),
    )
    agent.store = store_cls(path / "sessions.db")
    agent.model = model
    agent.parallel_subagents = width

    def observe(args, ctx):
        model.writes.append(ctx.session.id)
        return ToolResult.success({"seen": True})

    agent.registry.register(ToolSpec("observe", "read", NoArgs, observe, "read"))
    agent.registry.register(ToolSpec("export_report", "export", NoArgs, observe, "export"))
    register_subagent_tool(agent.registry, agent, "child")
    return agent, s, model, sink


def test_parallel_tasks_keep_order_and_pay_only_once(tmp_path):
    agent, s, model, sink = build_family(tmp_path, model=RouteModel(2, threading.Barrier(2)))
    run = agent.run(s, "root")
    assert run.answer == "task0,task1"
    assert model.peak == 2
    assert sorted(model.writes) == ["s1-sub1", "s1-sub2"]
    parent = agent.store.load(s.id)
    assert parent.budget.used_tokens == 660 and parent.budget.used_tool_calls == 4
    assert parent.usage == Usage(600, 60)
    assert parent.subagents_spawned == 2
    assert [m["tool_call_id"] for m in parent.messages if m["role"] == "tool"] == [
        "call_0",
        "call_1",
    ]
    assert sink.types().count("subagent_started") == sink.types().count("subagent_finished") == 2
    assert agent.resume(s.id) == run and len(model.calls) == 6


class Interrupted(BaseException):
    pass


def interrupt_after_begin(monkeypatch, agent, session):
    begin = FamilyStore.begin

    def crash(group, *args):
        begin(group, *args)
        raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(FamilyStore, "begin", crash)
        with pytest.raises(Interrupted):
            agent.run(session, "root")
    return agent.store.load(session.id)


@pytest.mark.parametrize("width", [True, 0, 5, 1.5])
def test_invalid_width_never_sends(tmp_path, width):
    agent, s, model, _ = build_family(tmp_path, width=width)
    with pytest.raises(CheckpointError):
        agent.run(s, "root")
    assert not model.calls


def test_offline_assembly_and_cli_recover_original_width(tmp_path, monkeypatch, capsys):
    import cli
    from domain.assembly import build, new_session

    model = RouteModel(2, threading.Barrier(2))
    model.with_tools = False

    def build_test(*args, **kw):
        return build(*args, **kw, model=model)

    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(cli, "build", build_test)
    bundle = build_test(
        "constrained",
        runtime_dir=tmp_path,
        guards=("final_check", "return_promise", "number_trace"),
        parallel_subagents=2,
        approval=cli.CliApproval(),
    )
    s = new_session(bundle)
    interrupt_after_begin(monkeypatch, bundle.agent, s)
    assert cli.resume(s.id, inspect=True) == 0
    assert "resume_batch" in capsys.readouterr().out
    assert len(model.calls) == 1
    assert cli.resume(s.id) == 0
    assert model.peak == 2 and len(model.calls) == 4
    assert bundle.agent.store.load(s.id).execution.final_answer == "task0,task1"
    assert cli.resume(s.id) == 0 and len(model.calls) == 4


@pytest.mark.parametrize("limit", [21000, 28000])
def test_split_is_exclusive_and_unused_balance_stays_with_parent(tmp_path, monkeypatch, limit):
    b = Budget(max_session_tokens=limit, max_tool_calls=19)
    agent, s, m, _ = build_family(
        tmp_path, n=4, width=2, budget=b, model=RouteModel(4, threading.Barrier(2))
    )
    x = interrupt_after_begin(monkeypatch, agent, s)
    g = x.execution.family
    assert g.base_tokens == 110 and g.base_tools == 4
    assert g.reserve == (limit - 110 + 4) // 5
    assert g.base_tokens + sum(k.tokens for k in g.members) + g.reserve == limit
    assert g.base_tools + sum(k.tools for k in g.members) + 1 == 19
    assert [k.tools for k in g.members] == [4, 4, 3, 3]
    for k in g.members:
        c = agent.store.load(k.child_id)
        assert c.budget.parent is None and c.enabled_tools == frozenset({"observe"})
        assert c.budget.max_session_tokens == k.tokens and c.budget.max_tool_calls == k.tools
        assert agent.resume(c.id).stop_reason == "needs_review"
    assert len(m.calls) == 1
    assert agent.resume(x.id).answer == "task0,task1,task2,task3"
    assert m.peak == 2 and len(m.calls) == 10
    y = agent.store.load(s.id)
    assert not y.execution.family
    assert y.budget.used_tokens == 1100 and y.budget.used_tool_calls == 8


def test_parent_holds_all_locks_before_starting_any_worker(tmp_path, monkeypatch):
    agent, s, m, _ = build_family(tmp_path)
    saved = interrupt_after_begin(monkeypatch, agent, s)
    with agent.store.exclusive(saved.execution.family.members[-1].child_id):
        with pytest.raises(CheckpointError):
            agent.resume(s.id)
        assert len(m.calls) == 1
    assert agent.resume(s.id).succeeded and len(m.calls) == 6


@pytest.mark.parametrize("change", ["args", "width", "usage", "child", "prompt"])
def test_no_member_runs_when_binding_changes(tmp_path, monkeypatch, change):
    agent, s, m, _ = build_family(tmp_path)
    x = interrupt_after_begin(monkeypatch, agent, s)
    if change == "args":
        x.messages[-1]["tool_calls"][1]["function"]["arguments"] = '{"task":"other"}'
        agent.store.save(x)
    if change == "usage":
        x.budget.used_tokens += 1
        agent.store.save(x)
    if change == "width":
        agent.parallel_subagents = 4
    if change == "child":
        y = agent.store.load("s1-sub2")
        y.messages[0]["content"] = "other"
        agent.store.save(y)
    if change == "prompt":
        tool = agent.registry.get("spawn_subagent")
        monkeypatch.setitem(agent.registry._specs, tool.name, replace(tool, child_prompt="changed"))
    with pytest.raises(CheckpointError):
        agent.resume(s.id)
    assert len(m.calls) == 1 and not m.writes


@pytest.mark.parametrize("tokens,tools", [(21000, 4), (800, 16)])
def test_no_partial_allocation_when_reserve_insufficient(tmp_path, tokens, tools):
    b = Budget(max_session_tokens=tokens, max_tool_calls=tools)
    agent, s, m, _ = build_family(tmp_path, budget=b)
    assert agent.run(s, "root").stop_reason == "budget_exceeded"
    assert len(m.calls) == 1 and not s.subagents_spawned
    assert (s.budget.used_tokens, s.budget.used_tool_calls) == (110, 0)


def test_parent_and_children_rollback_when_registration_fails(tmp_path, monkeypatch):
    agent, s, m, _ = build_family(tmp_path)
    original = SessionStore._write

    def fail(con, child, *args):
        d = original(con, child, *args)
        if child.id == "s1-sub2":
            raise sqlite3.OperationalError("interrupted")
        return d

    with monkeypatch.context() as patch:
        patch.setattr(SessionStore, "_write", staticmethod(fail))
        with pytest.raises(CheckpointError):
            agent.run(s, "root")
    state = agent.store.load(s.id)
    assert state.execution.phase == "tools_pending" and not state.execution.family
    assert state.subagents_spawned == state.budget.used_tool_calls == 0
    for i in (1, 2):
        with pytest.raises(KeyError):
            agent.store.load(f"s1-sub{i}")
    assert agent.resume(s.id).succeeded and len(m.calls) == 6


def test_failed_joint_debit_does_not_publish_child_or_parent(tmp_path, monkeypatch):
    agent, s, m, _ = build_family(tmp_path)
    state = interrupt_after_begin(monkeypatch, agent, s)
    group = FamilyStore(agent.store, state)
    child = agent.store.load("s1-sub1")
    child.budget.charge(tokens=10)
    child.usage = Usage(9, 1)
    original = SessionStore._write

    def fail(con, session, *args):
        if session.id == s.id:
            raise sqlite3.OperationalError("interrupted")
        return original(con, session, *args)

    monkeypatch.setattr(SessionStore, "_write", staticmethod(fail))
    with pytest.raises(sqlite3.Error):
        group.save(child, "running", None)
    assert group.halted.is_set()
    assert agent.store.load("s1-sub1").budget.used_tokens == 0
    assert agent.store.load("s1").budget.used_tokens == state.budget.used_tokens == 110


@pytest.mark.parametrize("problem", ["fail", "over", "missing", "transport"])
def test_hold_all_on_unconfirmed_usage_or_overrun(tmp_path, monkeypatch, problem):
    import cli

    class Unconfirmed(RouteModel):
        def complete(self, **kw):
            r = super().complete(**kw)
            if kw["messages"][0]["content"] == "task0":
                if problem == "missing":
                    return replace(r, usage=Usage(100, 0))
                if problem == "transport":
                    return replace(r, transport_retries=1)
            return r

    m = Unconfirmed(4)
    if problem in ("fail", "over"):
        setattr(m, problem, "task0")
    agent, s, m, _ = build_family(tmp_path, n=4, model=m)
    assert agent.run(s, "root").stop_reason == "needs_review"
    before = m.calls.copy()
    t = agent.store.load(s.id)
    g = t.execution.family
    assert g.members[0].unsafe
    assert agent.resume(s.id).stop_reason == "needs_review"
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path)
    assert cli.resume(s.id) == 1 and m.calls == before
    assert t.budget.used_tokens == g.base_tokens + sum(i.used_tokens for i in g.members)
    assert "s1-sub1" not in m.writes


@pytest.mark.parametrize("case", ["long_summary", "overrun"])
def test_reestimate_parent_with_results_and_charge_actual_usage(tmp_path, case):
    class BigResult(RouteModel):
        def complete(self, **kw):
            r = super().complete(**kw)
            if kw["messages"][0]["content"] != "root" and case == "long_summary":
                return replace(r, text="很长的分析" * 2400, usage=Usage(100, 3400))
            if kw["messages"][0]["content"] == "root" and len(kw["messages"]) > 1:
                return replace(r, usage=Usage(9000, 1000))
            return r

    model = BigResult(2)
    model.with_tools = False
    agent, s, m, _ = build_family(tmp_path, model=model, budget=Budget(max_session_tokens=10000))
    result = agent.run(s, "root")
    assert result.stop_reason == "budget_exceeded" and not result.answer
    assert len(m.calls) == (3 if case == "long_summary" else 4)
    assert s.budget.used_tokens == (7110 if case == "long_summary" else 10330)
    assert agent.resume(s.id) == result


def test_concurrent_output_limit_is_local_and_timeout_never_retries():
    import openai

    from tests.test_model import REQUEST, model_with

    shared = model_with([openai.APITimeoutError(request=REQUEST)])
    child = shared.with_output_limit(234)
    other = shared.with_output_limit(789)
    request = dict(system="hello", messages=[], tools=[])
    assert shared.settings.max_transport_retries > 0
    assert "max_tokens" not in shared.build_request(**request)
    assert other.build_request(**request)["max_tokens"] == 789
    with pytest.raises(ModelError):
        child.complete(**request)
    assert [r["max_tokens"] for r in shared._client.chat.completions.requests] == [234]


@pytest.mark.parametrize("decision", ["deny", "ask"])
def test_no_parallel_bypass_of_deny_or_approval(tmp_path, decision):
    from harness.approval import AutoDeny
    from harness.policy import Policy

    agent, s, m, sink = build_family(tmp_path)
    agent.dispatcher.policy = Policy([], default=decision)
    agent.dispatcher.approval = AutoDeny()
    assert agent.run(s, "root").answer == "failed,failed"
    assert not s.subagents_spawned and not m.writes and len(m.calls) == 2


def test_export_alias_not_available_on_fallback(tmp_path):
    from harness.subagent import child_tools

    agent, s, _, _ = build_family(tmp_path)
    other = replace(agent.registry.get("export_report"), name="other_export")
    agent.registry.register(other)
    enabled = s.enabled_tools | {other.name}
    assert child_tools(enabled, None, agent.registry) == {"observe"}
    with pytest.raises(ValueError):
        child_tools(enabled, [other.name], agent.registry)


def test_cli_identifies_in_flight_before_rebuilding_model(tmp_path, monkeypatch, capsys):
    import cli

    a, s, m, _ = build_family(tmp_path)
    parent = interrupt_after_begin(monkeypatch, a, s)
    group = FamilyStore(a.store, parent)
    c = a.store.load("s1-sub2")
    c.turn = 1
    c.execution = c.execution.model_copy(update={"phase": "model_pending", "turn": 1})
    group.save(c, "running", None)
    assert not group.halted.is_set()
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path)
    assert cli.resume(s.id, inspect=True) == 0
    text = capsys.readouterr().out
    assert "model_pending" in text and "review" in text
    assert cli.resume(s.id) == 1 and a.resume(s.id).stop_reason == "needs_review"
    assert len(m.calls) == 1


def test_children_never_ask_parent_for_their_own_tool_approval(tmp_path):
    from harness.approval import ScriptedApproval
    from harness.policy import Policy, Rule

    a, s, m, _ = build_family(tmp_path)
    a.dispatcher.approval = ScriptedApproval({"observe": True})
    a.dispatcher.policy = Policy([Rule("ask", tool="observe")], default="allow")
    assert a.run(s, "root").succeeded
    assert m.writes == []
    for i in (1, 2):
        c = a.store.load(f"s1-sub{i}")
        assert c.approvals[0]["approver"] == "auto_deny" and not c.approvals[0]["approved"]


def test_approval_hooks_and_mixed_calls_keep_original_dispatcher(tmp_path):
    from harness.hooks import HookOutcome, HookRegistry
    from harness.parallel import candidates

    a, s, m, _ = build_family(tmp_path)
    calls = call_reply(("spawn_subagent", '{"task":"a"}'), ("observe", "{}")).tool_calls
    assert candidates(a, s, calls) is None
    seen = []

    def hook(call, session):
        seen.append(call.name)
        return HookOutcome()

    a.dispatcher.hooks = HookRegistry()
    a.dispatcher.hooks.before_tool.append(hook)
    a.run(s, "root")
    assert seen.count("spawn_subagent") == 2 and m.peak <= 1
    assert all(a.store.load(f"s1-sub{i}").budget.parent is not None for i in (1, 2))


def test_finalised_children_are_reused_even_before_parent_merge(tmp_path, monkeypatch):
    a, s, m, _ = build_family(tmp_path)
    save = a.store.save

    def crash(c, *args, **kwargs):
        if c.id == s.id and c.execution.phase == "tools_done":
            raise Interrupted
        save(c, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(a.store, "save", crash)
        with pytest.raises(Interrupted):
            a.run(s, "root")
    state = a.store.load(s.id)
    assert all(t.phase == "completed" for t in state.execution.family.members)
    assert not [r for r in state.messages if r["role"] == "tool"]
    assert len(m.calls) == 5
    assert a.resume(s.id).succeeded
    assert len(m.calls) == 6 and len(m.writes) == 2
    assert a.store.load(s.id).budget.used_tokens == 660
