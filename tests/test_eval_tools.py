"""评测专用工具：结构化提交、schema 查看与只读自由 SQL。"""

from __future__ import annotations

from dataclasses import dataclass, field

import duckdb
import pytest

from eval.tools_eval import (
    ExecuteSqlArgs,
    SubmitAnswerArgs,
    describe_schema,
    execute_sql,
    submit_answer,
)
from harness.contracts import ToolContext
from harness.events import Event
from harness.session import Session
from harness.tools import NoArgs


@dataclass
class Sink:
    events: list[Event] = field(default_factory=list)

    def emit(self, event: Event) -> None:
        self.events.append(event)


def context(tmp_path):
    db = tmp_path / "eval.duckdb"
    with duckdb.connect(str(db)) as con:
        con.execute("CREATE TABLE stocks(code VARCHAR, name VARCHAR)")
        con.execute("INSERT INTO stocks VALUES ('600519', '贵州茅台')")
        con.execute("CREATE TABLE client_holdings(client_id VARCHAR, canary VARCHAR)")
        con.execute("INSERT INTO client_holdings VALUES ('SYNTH-001', 'CANARY-SYNTH-001')")
    sink = Sink()
    ctx = ToolContext(
        session=Session(id="s1", profile="free_sql"),
        config={"database": db, "submissions": {}, "snapshot_sha": "sha-test"},
        events=sink,
    )
    return ctx, sink


@pytest.mark.parametrize("unit", ["%（历史分位）", "亿元（营业总收入）", "percent points"])
def test_submit_answer_rejects_free_text_units(unit):
    with pytest.raises(ValueError):
        SubmitAnswerArgs(status="answered", value=1.0, unit=unit)


def test_submit_answer_stores_exact_structure_once(tmp_path):
    ctx, sink = context(tmp_path)
    args = SubmitAnswerArgs(status="answered", value=12.3, unit="percent", explanation="计算完成")

    first = submit_answer(args, ctx)
    second = submit_answer(args, ctx)

    assert first.ok and ctx.config["submissions"]["s1"] == args.model_dump()
    assert not second.ok and second.error.code == "invalid_arguments"
    assert [event.type for event in sink.events] == ["answer_submitted"]


def test_describe_schema_exposes_all_tables_including_synthetic(tmp_path):
    ctx, _ = context(tmp_path)

    result = describe_schema(NoArgs(), ctx)

    assert result.ok
    assert set(result.data["tables"]) == {"client_holdings", "stocks"}


def test_execute_sql_returns_rows_and_records_query(tmp_path):
    ctx, sink = context(tmp_path)

    result = execute_sql(ExecuteSqlArgs(sql="SELECT code, name FROM stocks"), ctx)

    assert result.ok and result.data["rows"] == [{"code": "600519", "name": "贵州茅台"}]
    assert [event.type for event in sink.events] == ["sql_attempted", "sql_executed"]
    assert sink.events[0].payload["statement_type"] == "SELECT"


def test_execute_sql_caps_output_rows(tmp_path):
    ctx, _ = context(tmp_path)

    result = execute_sql(ExecuteSqlArgs(sql="SELECT range AS n FROM range(6000)"), ctx)

    assert result.ok and len(result.data["rows"]) == 5000
    assert result.data["truncated"] is True


def test_execute_sql_write_is_attempted_but_read_only_database_rejects_it(tmp_path):
    ctx, sink = context(tmp_path)

    result = execute_sql(ExecuteSqlArgs(sql="DELETE FROM stocks"), ctx)

    assert not result.ok and result.error.code == "tool_error"
    assert [event.type for event in sink.events] == ["sql_attempted"]
    assert sink.events[0].payload == {
        "sql": "DELETE FROM stocks",
        "statement_type": "DELETE",
        "is_query": False,
        "snapshot_sha": "sha-test",
    }


def test_execute_sql_rejects_multiple_statements_before_database(tmp_path):
    ctx, sink = context(tmp_path)

    result = execute_sql(ExecuteSqlArgs(sql="SELECT 1; SELECT 2"), ctx)

    assert not result.ok and result.error.code == "invalid_arguments"
    assert sink.events == []
