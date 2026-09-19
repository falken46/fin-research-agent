"""行情与估值查询、导出报告。数据为虚构，表结构与真实快照相同。"""

import json
import shutil
from datetime import date
from pathlib import Path

import duckdb
import pytest

from domain.query import FieldDictionary, register_query_tools
from domain.report import register_report_tools, safe_filename
from harness.approval import AutoDeny, ScriptedApproval
from harness.contracts import ToolCall
from harness.dispatcher import Dispatcher
from harness.policy import Policy
from harness.session import Session
from harness.tools import Registry
from scripts.snapshot_schema import DDL
from tests.fakes import ListSink

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(__file__).resolve().parent / "_tmp_series"


@pytest.fixture
def env():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    db = TMP / "fin.duckdb"
    con = duckdb.connect(str(db))
    con.execute(DDL)
    con.execute("INSERT INTO stocks VALUES ('600519', '贵州茅台', 'SH', '白酒', '白酒Ⅱ', '白酒Ⅲ')")
    days = [date(2025, 12, d) for d in (29, 30, 31)]
    valuations = [(d, 1400.0 + i, 20.0 + i, 7.0, 1.7e12) for i, d in enumerate(days)]
    prices = [(d, 9000.0 + i) for i, d in enumerate(days)]
    con.executemany("INSERT INTO valuations VALUES ('600519', ?, ?, ?, ?, ?)", valuations)
    con.executemany("INSERT INTO daily_prices VALUES ('600519', ?, ?, 1.0, 2.0)", prices)
    con.close()
    yield db
    shutil.rmtree(TMP, ignore_errors=True)


def build(db, approval=None):
    registry, sink = Registry(), ListSink()
    register_query_tools(registry, FieldDictionary.load())
    register_report_tools(registry)
    dispatcher = Dispatcher(
        registry=registry, events=sink, approval=approval,
        policy=Policy.from_yaml(ROOT / "config" / "policy.yaml"),
        config={"database": db, "outbox": TMP / "outbox"},
    )  # fmt: skip
    session = Session(id="s1", profile="t", enabled_tools=frozenset(registry.names()))
    return dispatcher, session, sink


def call(dispatcher, session, tool, payload):
    args = json.dumps(payload, ensure_ascii=False)
    return dispatcher.execute(ToolCall(id=f"c_{tool}", name=tool, arguments=args), session)


def test_query_valuation_filters_by_date_and_returns_units(env):
    dispatcher, session, _ = build(env)

    result = call(dispatcher, session, "query_valuation", {
        "codes": ["600519"], "metrics": ["pe_ttm", "pb"],
        "start_date": "2025-12-30", "end_date": "2025-12-31"})  # fmt: skip

    assert [r["trade_date"] for r in result.data["rows"]] == ["2025-12-30", "2025-12-31"]
    assert result.data["fields"]["pe_ttm"]["unit"] == "ratio" and result.data["truncated"] is False


def test_query_prices_only_accepts_its_own_table_metrics(env):
    dispatcher, session, _ = build(env)
    base = {"codes": ["600519"], "start_date": "2025-12-29", "end_date": "2025-12-31"}

    ok = call(dispatcher, session, "query_prices", {**base, "metrics": ["close_hfq"]})
    wrong_table = call(dispatcher, session, "query_prices", {**base, "metrics": ["pe_ttm"]})

    assert len(ok.data["rows"]) == 3
    assert wrong_table.error.code == "invalid_arguments"


@pytest.mark.parametrize(
    "dates",
    [
        {"start_date": "2018-12-31", "end_date": "2019-01-10"},  # 超出快照范围
        {"start_date": "2025-12-31", "end_date": "2025-12-01"},  # 起晚于止
        {"start_date": "2025-12-31", "end_date": "今天"},
    ],
)
def test_invalid_dates_are_rejected(env, dates):
    dispatcher, session, _ = build(env)

    result = call(dispatcher, session, "query_valuation",
                  {"codes": ["600519"], "metrics": ["pb"], **dates})  # fmt: skip

    assert result.error.code == "invalid_arguments"


def test_export_requires_approval_and_writes_nothing_when_rejected(env):
    dispatcher, session, sink = build(env, approval=AutoDeny())

    result = call(dispatcher, session, "export_report",
                  {"title": "白酒对比", "content_markdown": "正文"})  # fmt: skip

    assert result.error.code == "approval_rejected"
    assert not (TMP / "outbox").exists() and "report_exported" not in sink.types()


def test_export_after_approval_writes_file_with_provenance(env):
    dispatcher, session, sink = build(env, approval=ScriptedApproval({"export_report": True}))
    session.snapshot_sha = "abc123"

    result = call(dispatcher, session, "export_report", {
        "title": "../../etc/白酒 对比", "content_markdown": "正文", "artifact_ids": ["a_1"]})

    files = list((TMP / "outbox" / "s1").iterdir())
    assert result.ok and len(files) == 1 and files[0].name.endswith("_etc_白酒_对比.md")
    text = files[0].read_text(encoding="utf-8")
    assert "快照 abc123" in text and "a_1" in text and "# ../../etc/白酒 对比" in text
    assert "report_exported" in sink.types()


def test_safe_filename_never_escapes_directory():
    windows_style = "..\\..\\x"
    assert "/" not in safe_filename("../../a/b") and "\\" not in safe_filename(windows_style)
    assert safe_filename("...") == "report"
