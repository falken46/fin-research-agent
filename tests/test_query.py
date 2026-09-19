"""受约束查询。用虚构数据建一个微型库，表结构与真实快照相同。"""

import json
import shutil
from datetime import date
from pathlib import Path

import duckdb
import pytest

from domain.query import (
    FieldDictionary,
    assert_single_select,
    readonly,
    register_query_tools,
    render_select,
)
from harness.contracts import ToolCall
from harness.dispatcher import Dispatcher
from harness.session import Session
from harness.tools import Registry
from scripts.snapshot_schema import DDL
from tests.fakes import ListSink

TMP = Path(__file__).resolve().parent / "_tmp_query"
STOCKS = [
    ("600519", "贵州茅台", "SH", "白酒", "白酒Ⅱ", "白酒Ⅲ"),
    ("600036", "招商银行", "SH", "银行", "股份制银行Ⅱ", "股份制银行Ⅲ"),
]
FINANCIALS = [  # 虚构数值
    ("600519", date(2023, 12, 31), 1.5e11, 7.5e10, 91.5, 52.0, 34.0, 33.0, 20.0, 6.6e10, 59.5),
    ("600519", date(2024, 12, 31), 1.7e11, 8.6e10, 91.9, 52.3, 36.0, 35.0, 19.0, 9.2e10, 68.6),
    ("600036", date(2024, 12, 31), 3.4e11, 1.5e11, 53.0, 44.0, 14.5, 14.2, 89.8, 4.5e11, 5.7),
]


@pytest.fixture
def env():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    db = TMP / "fin.duckdb"
    con = duckdb.connect(str(db))
    con.execute(DDL)
    con.executemany("INSERT INTO stocks VALUES (?, ?, ?, ?, ?, ?)", STOCKS)
    con.executemany("INSERT INTO financials VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", FINANCIALS)
    con.close()

    registry, sink = Registry(), ListSink()
    register_query_tools(registry, FieldDictionary.load())
    dispatcher = Dispatcher(registry=registry, events=sink, config={"database": db})
    session = Session(id="s", profile="t", enabled_tools=frozenset(registry.names()))
    yield dispatcher, session, sink, db
    shutil.rmtree(TMP, ignore_errors=True)


def run(env, tool, payload):
    dispatcher, session, _, _ = env
    call = ToolCall(id="c", name=tool, arguments=json.dumps(payload, ensure_ascii=False))
    return dispatcher.execute(call, session)


def test_list_stocks_all_and_by_industry(env):
    everything = run(env, "list_stocks", {})
    banks = run(env, "list_stocks", {"industry": "银行"})

    assert [s["code"] for s in everything.data["stocks"]] == ["600519", "600036"]
    assert [s["name"] for s in banks.data["stocks"]] == ["招商银行"]


def test_unknown_industry_is_rejected_by_schema(env):
    result = run(env, "list_stocks", {"industry": "券商"})

    assert result.error.code == "invalid_arguments" and "白酒" in result.error.message


def test_query_financials_returns_only_requested_metrics_with_units(env):
    result = run(env, "query_financials", {
        "codes": ["600519"], "metrics": ["roe_weighted", "revenue"],
        "start_year": 2023, "end_year": 2024})  # fmt: skip

    rows = result.data["rows"]
    assert [r["report_date"] for r in rows] == ["2023-12-31", "2024-12-31"]
    assert set(rows[0]) == {"code", "report_date", "roe_weighted", "revenue"}
    assert result.data["fields"]["revenue"] == {"label": "营业总收入", "unit": "yuan"}
    assert result.data["names"] == {"600519": "贵州茅台"}


def test_bank_gross_margin_is_not_applicable_and_value_withheld(env):
    result = run(env, "query_financials", {
        "codes": ["600519", "600036"], "metrics": ["gross_margin"],
        "start_year": 2024, "end_year": 2024})  # fmt: skip

    by_code = {r["code"]: r for r in result.data["rows"]}
    assert by_code["600519"]["gross_margin"] == 91.9
    assert "gross_margin" not in by_code["600036"]  # 库里有值，但不交给模型
    assert result.data["not_applicable"][0]["code"] == "600036"
    assert "银行" in result.data["not_applicable"][0]["reason"]


def test_codes_outside_pool_are_reported(env):
    result = run(env, "query_financials", {
        "codes": ["000858"], "metrics": ["revenue"], "start_year": 2024, "end_year": 2024})

    assert result.error.code == "invalid_arguments" and "000858" in result.error.message


@pytest.mark.parametrize(
    "payload, fragment",
    [
        ({"metrics": ["volume"]}, "metrics"),  # 不在白名单（单位未核验的列）
        ({"metrics": ["毛利率"]}, "metrics"),
        ({"start_year": 2018}, "start_year"),
        ({"start_year": 2025, "end_year": 2023}, "start_year 不能晚于 end_year"),
        ({"codes": ["600519; DROP TABLE stocks"]}, "codes"),
        ({"sql": "SELECT * FROM stocks"}, "sql"),  # 多余字段不接受
    ],
)
def test_arguments_outside_whitelist_are_rejected(env, payload, fragment):
    base = {"codes": ["600519"], "metrics": ["revenue"], "start_year": 2023, "end_year": 2024}

    result = run(env, "query_financials", {**base, **payload})

    assert result.error.code == "invalid_arguments" and fragment in result.error.message


def test_sql_is_recorded_with_bound_parameters(env):
    run(env, "query_financials", {
        "codes": ["600519"], "metrics": ["revenue"], "start_year": 2023, "end_year": 2023})

    executed = [e.payload for e in env[2].events if e.type == "sql_executed"]
    assert executed[-1]["params"] == [["600519"], 2023, 2023]
    assert "600519" not in executed[-1]["sql"]  # 值只走参数绑定，不拼进 SQL


def test_assembly_rejects_unknown_tables_and_bad_identifiers():
    with pytest.raises(ValueError, match="不允许的表"):
        render_select("client_holdings", ["code"], [], ["code"])
    with pytest.raises(ValueError, match="标识符"):
        render_select("financials", ["revenue; DROP TABLE stocks"], [], ["code"])


@pytest.mark.parametrize(
    "sql", ["DROP TABLE stocks", "SELECT 1; DROP TABLE stocks", "DELETE FROM stocks"]
)
def test_only_single_select_is_allowed(sql):
    with pytest.raises(ValueError, match="单条 SELECT"):
        assert_single_select(sql)


def test_readonly_connection_rejects_writes(env):
    with readonly(env[3]) as con, pytest.raises(duckdb.Error):
        con.execute("DELETE FROM stocks")


def test_missing_snapshot_becomes_tool_error(env):
    dispatcher, session, _, _ = env
    dispatcher.config["database"] = TMP / "missing.duckdb"

    result = run(env, "list_stocks", {})

    assert result.error.code == "tool_error" and "fetch_snapshot" in result.error.message
