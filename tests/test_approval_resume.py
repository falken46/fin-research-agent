"""单会话审批恢复。授权始终以原调用为单位，读回旧记录本身不能批准。"""

import json

import pytest

from harness.approval import CliApproval
from harness.checkpoint import CheckpointError
from harness.contracts import ToolResult
from harness.policy import Policy, Rule
from harness.session import SessionStore
from harness.tools import NoArgs, ToolSpec
from tests.fakes import call_reply, text_reply
from tests.test_loop import build
from tests.test_loop_checkpoint import Interrupted, RecordingStore


def scenario(tmp_path, answers=(), stop=None, *, reconcile=True, two=False):
    agent, s, model, events = build(
        [call_reply(("post", "{}"), *([("ping", "{}")] if two else [])), text_reply("ok")],
        enabled=("post", "ping"),
    )
    s.budget.max_session_tokens = 21000
    s.snapshot_sha = "snapshot"
    approved = iter(answers)
    prompts = []
    written = []

    def ask(prompt):
        prompts.append(prompt)
        return next(approved)

    def post(args, ctx):
        written.append(ctx.operation_id)
        return ToolResult.success({"done": True})

    def check(args, ctx):
        if ctx.operation_id in written:
            return ToolResult.success({"done": True})
        return None

    agent.registry.register(
        ToolSpec("post", "send", NoArgs, post, "export", reconcile=check if reconcile else None)
    )
    d = agent.dispatcher
    d.config["outbox"] = tmp_path / "outbox"
    d.approval = CliApproval(read=ask, write=lambda _: None, approver="tester")
    d.policy = Policy([Rule("ask", risk="export"), Rule("allow", risk="read")])
    agent.store = RecordingStore(tmp_path / "db", stop)
    return agent, s, model, events, prompts, written


def reconnect(agent):
    agent.store = SessionStore(agent.store.db_path)


@pytest.mark.parametrize("answer", ["y", "n"])
def test_defer_requires_explicit_new_decision(tmp_path, answer):
    agent, s, model, events, prompts, written = scenario(tmp_path, ["稍后", answer], two=True)
    assert agent.run(s, "q").stop_reason == "awaiting_approval"
    reconnect(agent)
    waiting = agent.store.load("s1")
    assert waiting.execution.phase == "waiting_approval"
    assert waiting.budget.used_tool_calls == 1 and waiting.approvals == []
    assert agent.resume("s1").stop_reason == "awaiting_approval"
    assert agent.store.load("s1") == waiting and len(prompts) == 1
    result = agent.resume("s1", request_approval=True)
    assert result.succeeded
    done = agent.store.load("s1")
    assert len(done.approvals) == 1 and done.approvals[0]["approved"] == (answer == "y")
    assert done.approvals[0]["operation_id"] == waiting.execution.operation_id
    assert len(waiting.execution.operation_id) == 64
    assert written == ([waiting.execution.operation_id] if answer == "y" else [])
    assert done.budget.used_tool_calls == 2 and done.budget.used_tokens == 220
    assert len(prompts) == 2 and len(model.requests) == 2
    assert events.types().count("tool_call_proposed") == 2
    assert events.types().count("approval_resolved") == 1
    assert [m["tool_call_id"] for m in done.messages if m["role"] == "tool"] == ["call_0", "call_1"]
    assert agent.resume("s1") == result
    assert len(prompts) == 2 and len(written) == int(answer == "y")


def test_deferred_twice_never_charges_again(tmp_path):
    agent, s, model, _, prompts, writes = scenario(tmp_path, ["later", "稍后", "y"])
    agent.run(s, "q")
    assert agent.resume("s1", request_approval=True).stop_reason == "awaiting_approval"
    assert agent.store.load("s1").budget.used_tool_calls == 1
    assert not writes and len(model.requests) == 1
    assert agent.resume("s1", request_approval=True).succeeded
    assert len(writes) == 1 and len(prompts) == 3


@pytest.mark.parametrize(
    "change", ["arguments", "name", "snapshot", "profile", "policy", "destination"]
)
def test_change_cannot_inherit_approval(tmp_path, change):
    agent, s, model, sink, prompts, written = scenario(tmp_path, ["later", "y"])
    agent.run(s, "q")
    st = agent.store.load("s1")
    if change == "arguments":
        st.messages[-1]["tool_calls"][0]["function"]["arguments"] = '{"extra":1}'
    elif change == "name":
        st.messages[-1]["tool_calls"][0]["function"]["name"] = "ping"
    elif change == "policy":
        agent.dispatcher.policy = Policy([Rule("allow", risk="export")])
    elif change == "destination":
        agent.dispatcher.config["outbox"] = tmp_path / "new"
    elif change == "snapshot":
        st.snapshot_sha = "changed"
    else:
        st.profile = "other"
    # 保存一份和表校验一致的修改，核对审批本身仍绑定原请求。
    agent.store.save(st)
    with pytest.raises(CheckpointError):
        agent.resume(s.id, request_approval=True)
    assert len(prompts) == len(model.requests) == 1
    assert not written and "tool_started" not in sink.types()


@pytest.mark.parametrize("answer", ["y", "n"])
def test_decision_is_not_an_execution_receipt(tmp_path, answer):
    def cut(s):
        return s.execution.phase == "tool_pending" and bool(s.approvals)

    agent, s, model, events, prompts, written = scenario(tmp_path, [answer], cut)
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    reconnect(agent)
    result = agent.resume(s.id)
    after = agent.store.load(s.id)
    if answer == "y":
        assert result.stop_reason == "needs_review" and len(model.requests) == 1
    else:
        assert result.succeeded
        assert json.loads(after.messages[2]["content"])["error"]["code"] == "approval_rejected"
    assert not written and len(prompts) == 1 and after.budget.used_tool_calls == 1


@pytest.mark.parametrize("receipt", [False, True])
def test_effect_before_checkpoint_no_reexecution(tmp_path, receipt):
    agent, s, model, sink, prompts, written = scenario(tmp_path, ["y"], reconcile=receipt)
    old = sink.emit

    def cut(event):
        if event.type == "tool_finished":
            raise Interrupted
        old(event)

    sink.emit = cut
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    sink.emit = old
    reconnect(agent)
    result = agent.resume(s.id)
    assert result.stop_reason == ("completed" if receipt else "needs_review")
    assert agent.resume(s.id) == result
    after = agent.store.load(s.id)
    assert len(written) == len(prompts) == len(after.approvals) == 1
    assert after.budget.used_tool_calls == 1
    assert len(model.requests) == (2 if receipt else 1)
    assert sink.types().count("tool_started") == 1
    assert sink.types().count("tool_reconciled") == int(receipt)


def test_cli_approval_requires_confirmation_and_has_real_receipt(tmp_path, monkeypatch, capsys):
    import cli
    from domain.assembly import build, new_session
    from tests.fakes import ScriptedModel

    def eof(_):
        raise EOFError

    args = json.dumps({"title": "Review", "content_markdown": "local only"})
    model = ScriptedModel([call_reply(("export_report", args)), text_reply("报告已保存")])
    guards = ("final_check", "return_promise", "number_trace")
    bundle = build(model=model, runtime_dir=tmp_path, approval=CliApproval(read=eof), guards=guards)
    s = new_session(bundle)
    assert bundle.agent.run(s, "q").stop_reason == "awaiting_approval"
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path)
    command = ["resume", s.id]
    assert cli.main([*command, "--inspect"]) == 0
    assert cli.main(command) == 1
    assert not list(tmp_path.rglob("*.md")) and len(model.requests) == 1
    monkeypatch.setattr(cli, "build", lambda *a, **kw: build(*a, model=model, **kw))
    monkeypatch.setattr(cli, "CliApproval", lambda: CliApproval(read=lambda _: "y"))
    assert cli.main([*command, "--request-approval"]) == 0
    assert cli.main([*command, "--request-approval"]) == 1
    assert cli.main(command) == 0 and len(model.requests) == 2
    done = bundle.agent.store.load(s.id)
    assert done.budget.used_tool_calls == len(done.approvals) == 1
    assert len(list((tmp_path / "outbox").rglob("*.md"))) == 1
    trace = cli.load_events(bundle.trace.path_of(s.id))
    assert sum(e["type"] == "report_exported" for e in trace) == 1
    assert done.approvals[0]["operation_id"] in capsys.readouterr().out


def test_pre_binding_wait_cannot_be_promoted(tmp_path):
    agent, s, model, _, prompts, written = scenario(tmp_path, ["稍后"])
    agent.run(s, "q")
    saved = agent.store.load(s.id)
    saved.execution = saved.execution.model_copy(update={"operation_id": None})
    agent.store.save(saved)
    assert agent.resume(s.id, request_approval=True).stop_reason == "needs_review"
    assert len(model.requests) == len(prompts) == 1 and not written


def test_final_tool_credit_is_not_recharged(tmp_path):
    agent, s, model, _, prompts, written = scenario(tmp_path, ["稍后", "y"])
    s.budget.max_tool_calls = 1
    agent.run(s, "q")
    assert agent.resume(s.id, request_approval=True).stop_reason == "budget_exceeded"
    assert len(model.requests) == len(written) == agent.store.load(s.id).budget.used_tool_calls == 1
    assert len(prompts) == 2


@pytest.mark.parametrize("where", ["approval", "hook"])
def test_change_after_prompt_does_not_write(tmp_path, where):
    from harness.hooks import HookOutcome, HookRegistry

    agent, s, _, sink, _, written = scenario(tmp_path, ["y"])

    def change(*args):
        agent.dispatcher.config["outbox"] = tmp_path / "changed"
        return HookOutcome() if where == "hook" else "y"

    if where == "hook":
        agent.dispatcher.hooks = HookRegistry(before_tool=[change])
    else:
        agent.dispatcher.approval.read = change
    with pytest.raises(CheckpointError):
        agent.run(s, "q")
    assert not written and "tool_started" not in sink.types()


def test_reconcile_checks_turn_of_decision(tmp_path):
    agent, s, _, _, _, written = scenario(
        tmp_path, ["n"], lambda s: s.execution.phase == "tool_pending" and bool(s.approvals)
    )
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    reconnect(agent)
    saved = agent.store.load(s.id)
    saved.approvals[-1]["turn"] += 1
    agent.store.save(saved)
    with pytest.raises(CheckpointError):
        agent.resume(s.id)
    assert not written


def test_trace_ahead_of_checkpoint_uses_distinct_event(tmp_path):
    agent, s, _, sink, _, written = scenario(tmp_path, ["y"])
    original = sink.emit

    def cut(event):
        original(event)
        if event.type == "tool_finished":
            raise Interrupted

    sink.emit = cut
    with pytest.raises(Interrupted):
        agent.run(s, "q")
    sink.emit = original
    reconnect(agent)
    assert agent.resume(s.id).succeeded
    assert len(written) == sink.types().count("tool_finished") == 1
    assert sink.types().count("tool_reconciled") == 1
