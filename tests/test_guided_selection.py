"""短上下文投影只影响本次请求，附带完整历史与恢复的定向控制。"""

import json
from dataclasses import replace

import pytest

from domain.annual_selection import selection_step
from domain.assembly import build
from harness.request_view import InvalidStep, RequestIdentity, active_request, request_scope
from harness.resume import runtime_key
from harness.session import Session
from tests.fakes import ScriptedModel, call_reply
from tests.test_annual_selection import QUESTION, fixture


def task():
    s = fixture()
    root = Session(id="session", profile="test")
    root.enabled_tools = frozenset({"query_financials", "spawn_subagent"})
    root.append_user(QUESTION)
    root.append_assistant(
        call_reply(
            *[
                ("spawn_subagent", json.dumps({"task": task}))
                for task in (s.messages[0]["content"], "乙 900022")
            ]
        )
    )
    s.enabled_tools = frozenset({"query_financials"})
    s.messages = s.messages[:3]
    return s, root


def test_current_step_uses_tie_rule_and_keeps_original_messages():
    s, parent = task()
    before = json.dumps(s.messages)
    view = selection_step(s, parent)
    assert view.arguments == dict(
        codes=["900011"], metrics=["gross_margin"], start_year=2021, end_year=2022
    )
    assert "net_income" not in view.instruction and "900022" not in view.instruction
    assert json.dumps(s.messages) == before
    first = selection_step(replace(s, messages=s.messages[:1]), parent)
    assert first.arguments["metrics"] == ["net_income"]
    assert view.matches(
        call_reply(("query_financials", json.dumps(view.arguments, sort_keys=True)))
    )


@pytest.mark.parametrize(
    "error",
    [
        "snapshot",
        "id",
        "query",
        "missing",
        "unpaired",
        "duplicate",
        "mismatch",
        "permission",
        "unavailable",
    ],
)
def test_invalid_evidence_blocks_projection(error):
    s, parent = task()
    if error == "snapshot":
        s.snapshot_sha = "different"
    if error == "id":
        s.parent_id = "other"
    if error == "query":
        s.messages[-2]["tool_calls"][0]["function"]["name"] = "export_report"
    if error == "missing":
        s.messages[-1]["content"] = '{"ok":false}'
    if error == "unpaired":
        s.messages.pop()
    if error == "duplicate":
        parent.messages[-1]["tool_calls"][1] = parent.messages[-1]["tool_calls"][0]
    if error == "mismatch":
        s.messages[0]["content"] = "900022"
    if error == "permission":
        s.enabled_tools = frozenset()
    if error == "unavailable":
        parent.enabled_tools = frozenset()
    with pytest.raises(InvalidStep):
        selection_step(s, parent)


@pytest.mark.parametrize(
    "drift", ["metric", "year", "extra", "duplicate", "tool", "malformed", "batch", "type"]
)
def test_proposed_call_must_match_the_bound_step(drift):
    s, parent = task()
    step = selection_step(s, parent)
    args = dict(step.arguments)
    if drift == "metric":
        args["metrics"] = ["net_income"]
    if drift == "year":
        args["start_year"] = 2020
    if drift == "extra":
        args["codes"] = [*args["codes"], "900022"]
    if drift == "type":
        args["start_year"] = 2021.0
    raw = json.dumps(args)
    if drift == "duplicate":
        raw = '{"start_year":2000,' + raw[1:]
    if drift == "malformed":
        raw = "{"
    name = "spawn_subagent" if drift == "tool" else step.tool
    assert not step.matches(call_reply(*[(name, raw)] * (2 if drift == "batch" else 1)))


def test_resume_contract_and_ordinary_questions(tmp_path):
    a = build(model=ScriptedModel([]), runtime_dir=tmp_path, guided_selection=True).agent
    s, parent = task()
    tools = a.registry.schemas(s.enabled_tools)
    assert runtime_key(a, s, tools) != runtime_key(replace(a, step_request=None), s, tools)
    parent.messages[0]["content"] = "普通问题"
    assert a.step_request(s, parent) is None
    with pytest.raises(ValueError):
        build(model=ScriptedModel([]), runtime_dir=tmp_path, guided_selection=1)


def test_request_scope_cannot_leak_after_failure():
    key = RequestIdentity("child", 2, 5)
    assert active_request.get() is None
    with pytest.raises(TimeoutError), request_scope(key):
        assert active_request.get() == key
        raise TimeoutError
    assert active_request.get() is None


@pytest.mark.parametrize("guided", [True, False])
def test_cli_resumes_the_same_projection_and_token_budget(tmp_path, monkeypatch, guided):
    import cli
    from domain.assembly import new_session
    from tests.fakes import text_reply
    from tests.test_loop_checkpoint import Interrupted, RecordingStore

    model = ScriptedModel([text_reply("finished")])
    bundle = build(
        model=model,
        runtime_dir=tmp_path,
        approval=cli.CliApproval(),
        guards=("final_check", "return_promise", "number_trace"),
        guided_selection=guided,
    )
    s = new_session(bundle)
    s.budget.max_session_tokens = 21000
    bundle.agent.store = RecordingStore(
        tmp_path / "sessions.db", lambda z: z.execution.phase == "ready"
    )
    with pytest.raises(Interrupted):
        bundle.agent.run(s, "ordinary")
    monkeypatch.setattr(cli, "RUNTIME_DIR", tmp_path)
    monkeypatch.setattr(cli, "build", lambda *a, **kw: build(*a, model=model, **kw))
    assert cli.main(["resume", s.id]) == 0
    assert len(model.requests) == 1
    assert bundle.agent.store.load(s.id).budget.max_session_tokens == 21000


def test_cli_can_lower_but_never_increase_a_new_budget(tmp_path, monkeypatch):
    import cli
    from tests.fakes import text_reply

    model = ScriptedModel([text_reply("ok")])
    created = []

    def local(*a, **kw):
        b = build(*a, model=model, runtime_dir=tmp_path, **kw)
        created.append(b)
        return b

    monkeypatch.setattr(cli, "build", local)
    for bound in (0, -1, 200001):
        assert cli.main(["ask", "q", "--session-tokens", str(bound)]) == 1
    assert not model.requests
    assert cli.main(["ask", "q", "--session-tokens", "21000", "--guided-selection"]) == 0
    assert created[-1].agent.step_request is selection_step
    assert len(model.requests) == 1


@pytest.mark.parametrize("bad", [False, True])
def test_step_after_child_interruption_reuses_only_verified_prefix(tmp_path, monkeypatch, bad):
    from domain.assembly import new_session
    from harness.contracts import ToolResult
    from harness.progress import LoopProgress
    from tests.fakes import text_reply
    from tests.test_parallel_subagents import Interrupted

    def query(code, metric, y):
        return call_reply(
            (
                "query_financials",
                json.dumps(dict(codes=[code], metrics=[metric], start_year=y, end_year=2022)),
            )
        )

    codes = ["900011", "900022"]
    calls = [
        (
            "spawn_subagent",
            json.dumps(dict(task="查" + code + "的年报", tools=["query_financials"])),
        )
        for code in codes
    ]
    replies = [call_reply(*calls)]
    for i, c in enumerate(codes):
        replies.append(query(c, "net_profit_parent", 2020))
        replies.append(query(c, "gross_margin", 2020 if bad and i == 0 else 2021))
    if bad:
        replies.append(text_reply('{"rows":[]}'))
    model = ScriptedModel(replies)
    bundle = build(model=model, runtime_dir=tmp_path, guided_selection=True)
    a = bundle.agent
    answers = []

    def fetch(args, ctx):
        code = args.codes[0]
        metric = args.metrics[0]
        answers.append((code, metric))
        nums = [1, 8, 8] if metric == "net_profit_parent" else [2.255, 10.995 + codes.index(code)]
        return ToolResult.success(
            {
                "rows": [
                    {"report_date": f"{args.start_year + i}-12-31", "code": code, metric: v}
                    for i, v in enumerate(nums)
                ],
                "fields": {metric: {"unit": "percent"}},
            }
        )

    tool = a.registry.get("query_financials")
    monkeypatch.setitem(a.registry._specs, tool.name, replace(tool, handler=fetch))
    s = new_session(bundle)
    s.budget.max_session_tokens = 21000
    original = LoopProgress.save

    def cut(progress, phase, **kw):
        original(progress, phase, **kw)
        if phase == "tools_done" and progress.session.parent_id:
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(LoopProgress, "save", cut)
        with pytest.raises(Interrupted):
            a.run(s, QUESTION.replace("net_income", "net_profit_parent"))
    assert len(model.requests) == 2 and len(answers) == 1
    result = a.resume(s.id)
    assert a.resume(s.id) == result
    assert len(answers) == (3 if bad else 4)
    assert answers.count(("900011", "net_profit_parent")) == 1
    assert all(len(r["messages"]) == 1 and len(r["tools"]) == 1 for r in model.requests[1:5])
    if bad:
        assert ("900011", "gross_margin") not in answers
        assert result.stop_reason == "output_blocked" and not result.answer
    else:
        assert json.loads(result.answer)["higher"] == "900022"
        assert len(model.requests) == 5
        assert len(a.store.load(s.id + "-sub1").messages) == 6
