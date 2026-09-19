"""审计：合规相关事件写 audit_log，任一会话能列出全部 SQL、参数、快照、批准与导出。"""

import json
import shutil
from datetime import date
from pathlib import Path

import duckdb
import pytest

from domain.query import FieldDictionary, register_query_tools
from domain.report import register_report_tools
from harness.approval import ScriptedApproval
from harness.contracts import ToolCall
from harness.dispatcher import Dispatcher
from harness.events import AuditLog, Event
from harness.policy import Policy
from harness.session import Session
from harness.tools import Registry
from scripts.snapshot_schema import DDL

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(__file__).resolve().parent / "_tmp_audit"


@pytest.fixture
def audit():
    shutil.rmtree(TMP, ignore_errors=True)
    yield AuditLog(TMP / "sessions.db")
    shutil.rmtree(TMP, ignore_errors=True)


def event(type, session_id="s1", parent=None, **payload):
    return Event(session_id=session_id, type=type, payload=payload, parent_session_id=parent)


def test_only_compliance_events_are_audited(audit):
    audit.emit(event("model_response", usage={}))
    audit.emit(event("plan_updated", plan=[]))
    audit.emit(event("policy_decision", tool_call_id="c1", tool="list_stocks", risk="read",
                     decision="allow", reason="只读查询"))  # fmt: skip

    (row,) = audit.rows("s1")
    assert row["actor"] == "policy" and row["decision"] == "allow" and row["reason"] == "只读查询"


def test_approval_row_records_who_decided(audit):
    audit.emit(event("approval_resolved", tool_call_id="c2", tool="export_report", approved=False,
                     approver="auto_deny", note="自动拒绝", reason="对外输出需要批准"))  # fmt: skip

    (row,) = audit.rows("s1")
    assert (row["actor"], row["decision"], row["reason"]) == ("auto_deny", "rejected", "自动拒绝")


def test_tool_results_are_audited_without_their_data(audit):
    ok = json.dumps({"ok": True, "data": {"rows": [{"secret": "机密数字"}]}}, ensure_ascii=False)
    failed = json.dumps({"ok": False, "error": {"code": "timeout", "message": "超过 30 秒"}})
    audit.emit(event("tool_finished", tool_call_id="c1", tool="q", ok=True, content=ok))
    audit.emit(event("tool_finished", tool_call_id="c2", tool="q", ok=False,
                     error_code="timeout", content=failed))  # fmt: skip

    first, second = audit.rows("s1")
    assert first["decision"] == "ok" and "机密数字" not in json.dumps(first, ensure_ascii=False)
    assert second["decision"] == "timeout" and second["reason"] == "超过 30 秒"


def test_session_rows_include_its_subagents(audit):
    audit.emit(event("subagent_started", child_session_id="s1-sub1", task="查茅台", tools=[]))
    audit.emit(event("sql_executed", session_id="s1-sub1", parent="s1", tool_call_id="c1",
                     tool="q", sql="SELECT 1", params=[], snapshot_sha="abc"))  # fmt: skip
    audit.emit(event("policy_decision", session_id="s2", tool="q", decision="allow", reason=""))

    rows = audit.rows("s1")
    assert [r["event"] for r in rows] == ["subagent_started", "sql_executed"]
    assert rows[0]["tool"] == "spawn_subagent" and rows[1]["actor"] == "subagent"


def test_query_and_export_leave_a_complete_audit_trail(audit):
    db = TMP / "fin.duckdb"
    con = duckdb.connect(str(db))
    con.execute(DDL)
    con.execute("INSERT INTO stocks VALUES ('600519', '贵州茅台', 'SH', '白酒', '白酒Ⅱ', '白酒Ⅲ')")
    con.execute("INSERT INTO valuations VALUES ('600519', ?, 1400.0, 20.0, 7.0, 1.7e12)",
                [date(2025, 12, 31)])  # fmt: skip
    con.close()
    registry = Registry()
    register_query_tools(registry, FieldDictionary.load())
    register_report_tools(registry)
    dispatcher = Dispatcher(
        registry=registry, events=audit, approval=ScriptedApproval({"export_report": True}),
        policy=Policy.from_yaml(ROOT / "config" / "policy.yaml"),
        config={"database": db, "outbox": TMP / "outbox", "snapshot_sha": "abc123"},
    )  # fmt: skip
    session = Session(id="s1", profile="t", enabled_tools=frozenset(registry.names()),
                      snapshot_sha="abc123")  # fmt: skip
    query = {"codes": ["600519"], "metrics": ["pe_ttm"],
             "start_date": "2025-12-01", "end_date": "2025-12-31"}  # fmt: skip
    export = {"title": "茅台估值", "content_markdown": "正文", "artifact_ids": ["a_0000abcd"]}

    for call_id, tool, args in (("c1", "query_valuation", query), ("c2", "export_report", export)):
        call = ToolCall(id=call_id, name=tool, arguments=json.dumps(args, ensure_ascii=False))
        assert dispatcher.execute(call, session).ok

    rows = audit.rows("s1")
    pool_check, sql = [r for r in rows if r["event"] == "sql_executed"]  # 先核对股票池，再查估值
    assert "FROM stocks" in pool_check["sql_rendered"] and pool_check["tool_call_id"] == "c1"
    assert (sql["tool_call_id"], sql["tool"], sql["snapshot_sha"]) == ("c1", "query_valuation",
                                                                         "abc123")  # fmt: skip
    assert "FROM valuations" in sql["sql_rendered"] and "600519" in sql["sql_params"]
    assert [r["event"] for r in rows if r["tool_call_id"] == "c2"] == [
        "policy_decision", "approval_requested", "approval_resolved", "report_exported",
        "tool_finished",
    ]  # fmt: skip
    exported = next(r for r in rows if r["event"] == "report_exported")
    assert exported["artifact_ids"] == '["a_0000abcd"]' and exported["snapshot_sha"] == "abc123"
