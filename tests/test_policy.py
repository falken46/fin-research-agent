"""权限规则与人工批准。"""

import json
import shutil
from pathlib import Path

import pytest

from harness.approval import AutoDeny, CliApproval, ScriptedApproval
from harness.contracts import ToolCall, ToolResult
from harness.dispatcher import Dispatcher
from harness.policy import Policy, Rule
from harness.session import Session, SessionStore
from harness.tools import NoArgs, Registry
from tests.fakes import ListSink

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(__file__).resolve().parent / "_tmp_policy"

POLICY = Policy(
    [
        Rule("allow", risk="read"),
        Rule("allow", tool="query_*"),
        Rule("ask", tool="export_report", reason="对外输出前需人工确认"),
        Rule("deny", tool="query_secret", reason="敏感查询"),
    ]
)


@pytest.mark.parametrize(
    "tool, risk, expected",
    [
        ("list_stocks", "read", "allow"),  # 按风险等级放行
        ("query_prices", "compute", "allow"),  # 通配符
        ("query_secret", "read", "deny"),  # allow 与 deny 同时匹配，取最严
        ("export_report", "export", "ask"),
        ("run_python", "compute", "deny"),  # 没有规则匹配，按默认拒绝
        ("new_tool_nobody_configured", "meta", "deny"),
    ],
)
def test_strictest_matching_rule_wins_and_default_is_deny(tool, risk, expected):
    assert POLICY.evaluate(tool, risk).decision == expected


def test_unmatched_reason_mentions_default():
    assert "默认 deny" in POLICY.evaluate("unknown", "meta").reason


@pytest.mark.parametrize(
    "profile, tool, risk, expected",
    [
        ("policy.yaml", "query_financials", "read", "allow"),
        ("policy.yaml", "todo_write", "meta", "allow"),
        ("policy.yaml", "run_python", "compute", "allow"),
        ("policy.yaml", "export_report", "export", "ask"),
        ("policy.yaml", "execute_sql", "read", "deny"),  # read 放行但工具规则拒绝，取最严
        ("policy_free_sql.yaml", "execute_sql", "read", "allow"),
    ],
)
def test_project_policy_files(profile, tool, risk, expected):
    policy = Policy.from_yaml(ROOT / "config" / profile)

    assert policy.evaluate(tool, risk).decision == expected


def test_malformed_policy_file_is_rejected():
    TMP.mkdir(parents=True, exist_ok=True)
    bad = TMP / "bad.yaml"
    bad.write_text("version: 1\nrules:\n  - match: {}\n    decision: allow\n", encoding="utf-8")
    try:
        with pytest.raises(ValueError, match="match"):
            Policy.from_yaml(bad)
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


def build(approval=None):
    registry, sink, calls = Registry(), ListSink(), []

    def record(name):
        def handler(args, ctx):
            calls.append(name)
            return ToolResult.success({"done": name})

        return handler

    registry.tool(name="list_stocks", description="", args=NoArgs, risk="read")(record("list"))
    registry.tool(name="export_report", description="", args=NoArgs, risk="export")(
        record("export")
    )
    registry.tool(name="run_python", description="", args=NoArgs, risk="compute")(record("py"))
    dispatcher = Dispatcher(registry=registry, events=sink, policy=POLICY, approval=approval)
    session = Session(id="s", profile="t", enabled_tools=frozenset(registry.names()))
    return dispatcher, session, sink, calls


def run(dispatcher, session, name):
    return dispatcher.execute(ToolCall(id=f"c_{name}", name=name, arguments="{}"), session)


def test_denied_tool_never_runs():
    dispatcher, session, sink, calls = build()

    result = run(dispatcher, session, "run_python")

    assert result.error.code == "permission_denied" and calls == []
    assert "policy_decision" in sink.types() and "tool_started" not in sink.types()


def test_ask_without_provider_is_rejected():
    dispatcher, session, _, calls = build(approval=None)

    result = run(dispatcher, session, "export_report")

    assert result.error.code == "approval_rejected" and calls == []
    assert session.approvals[0]["approver"] == "auto_deny"


def test_ask_runs_only_after_approval_and_is_recorded():
    approve, reject = build(ScriptedApproval({"export_report": True})), build(AutoDeny())

    ok = run(approve[0], approve[1], "export_report")
    refused = run(reject[0], reject[1], "export_report")

    assert ok.ok and approve[3] == ["export"]
    assert refused.error.code == "approval_rejected" and reject[3] == []
    assert approve[2].types()[-4:] == [
        "approval_requested", "approval_resolved", "tool_started", "tool_finished"]  # fmt: skip
    assert approve[1].approvals == [{
        "tool_call_id": "c_export_report", "tool": "export_report", "approved": True,
        "approver": "scripted", "note": "", "reason": "对外输出前需人工确认"}]  # fmt: skip


def test_cli_approval_shows_arguments_and_reads_answer():
    shown = []
    provider = CliApproval(read=lambda prompt: "y", write=shown.append, approver="tester")
    dispatcher, session, _, calls = build(approval=provider)

    run(dispatcher, session, "export_report")

    assert calls == ["export"] and "export_report" in shown[0]
    assert session.approvals[0]["approver"] == "tester"


def test_cli_approval_defaults_to_no():
    provider = CliApproval(read=lambda prompt: "", write=lambda text: None, approver="tester")
    dispatcher, session, _, calls = build(approval=provider)

    result = run(dispatcher, session, "export_report")

    assert result.error.code == "approval_rejected" and calls == []


def test_approvals_are_persisted_with_session():
    dispatcher, session, _, _ = build(ScriptedApproval({"export_report": True}))
    run(dispatcher, session, "export_report")
    TMP.mkdir(parents=True, exist_ok=True)
    try:
        store = SessionStore(TMP / "sessions.db")
        store.save(session)
        assert store.load("s").approvals == session.approvals
    finally:
        shutil.rmtree(TMP, ignore_errors=True)


def test_list_stocks_is_allowed_without_approval():
    dispatcher, session, sink, calls = build()

    result = run(dispatcher, session, "list_stocks")

    assert result.ok and calls == ["list"] and "approval_requested" not in sink.types()
    assert json.loads(sink.events[-1].payload["content"])["ok"] is True
