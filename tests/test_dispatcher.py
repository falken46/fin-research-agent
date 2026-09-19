"""工具注册表与调用流水线。"""

import json
import time
from typing import Literal

import pytest
from pydantic import BaseModel, Field

from harness.contracts import ToolCall, ToolContext, ToolResult
from harness.dispatcher import MAX_CONSECUTIVE_INVALID, Dispatcher
from harness.session import Session
from harness.tools import NoArgs, Registry
from tests.fakes import ListSink


class EchoArgs(BaseModel):
    metric: Literal["gross_margin", "roe_weighted"]
    year: int = Field(ge=2019, le=2025)


def build(timeout_s: float = 5.0):
    registry = Registry()

    @registry.tool(name="echo", description="回显参数", args=EchoArgs, risk="read")
    def echo(args: EchoArgs, ctx: ToolContext) -> ToolResult:
        return ToolResult.success({"metric": args.metric, "year": args.year})

    @registry.tool(name="boom", description="总是出错", args=NoArgs, risk="read")
    def boom(args, ctx):
        raise RuntimeError("数据库不可用")

    @registry.tool(name="slow", description="很慢", args=NoArgs, risk="read", timeout_s=0.05)
    def slow(args, ctx):
        time.sleep(0.5)
        return ToolResult.success({})

    sink = ListSink()
    session = Session(id="s1", profile="test", enabled_tools=frozenset({"echo", "boom", "slow"}))
    return Dispatcher(registry=registry, events=sink), session, sink


def call(name: str, args: str, call_id: str = "c1") -> ToolCall:
    return ToolCall(id=call_id, name=name, arguments=args)


def test_schemas_are_generated_from_pydantic_and_sorted():
    dispatcher, session, _ = build()

    schemas = dispatcher.registry.schemas(["slow", "echo", "not_registered"])

    assert [s["function"]["name"] for s in schemas] == ["echo", "slow"]
    params = schemas[0]["function"]["parameters"]
    assert params["properties"]["metric"]["enum"] == ["gross_margin", "roe_weighted"]
    assert params["properties"]["year"]["maximum"] == 2025


def test_duplicate_registration_is_rejected():
    registry = Registry()
    registry.tool(name="t", description="", args=NoArgs, risk="read")(lambda a, c: None)

    with pytest.raises(ValueError, match="重复注册"):
        registry.tool(name="t", description="", args=NoArgs, risk="read")(lambda a, c: None)


def test_broken_tool_definition_does_not_escape_pipeline():
    registry = Registry()
    registry.tool(name="broken", description="", args=BaseModel, risk="read")(lambda a, c: None)
    session = Session(id="s", profile="t", enabled_tools=frozenset({"broken"}))

    result = Dispatcher(registry=registry).execute(call("broken", "{}"), session)

    assert result.error.code == "tool_error" and "工具定义错误" in result.error.message


def test_success_path_records_events():
    dispatcher, session, sink = build()

    result = dispatcher.execute(call("echo", '{"metric": "roe_weighted", "year": 2023}'), session)

    assert result.ok and result.data == {"metric": "roe_weighted", "year": 2023}
    assert sink.types() == ["tool_call_proposed", "tool_started", "tool_finished"]
    assert json.loads(sink.events[-1].payload["content"])["ok"] is True


def test_unregistered_or_disabled_tool_is_not_available():
    dispatcher, session, _ = build()
    session.enabled_tools = frozenset({"echo"})

    for name in ("missing", "boom"):
        result = dispatcher.execute(call(name, "{}"), session)
        assert result.error.code == "tool_not_available"
        assert result.error.retryable is False


def test_invalid_json_and_schema_errors_are_returned_to_model():
    dispatcher, session, sink = build()

    bad_json = dispatcher.execute(call("echo", "{metric: roe"), session)
    bad_enum = dispatcher.execute(call("echo", '{"metric": "毛利率", "year": 2023}'), session)

    assert bad_json.error.code == bad_enum.error.code == "invalid_arguments"
    assert "metric" in bad_enum.error.message and "gross_margin" in bad_enum.error.message
    assert "arg_validation_failed" in sink.types()


def test_consecutive_invalid_arguments_stop_being_retryable():
    dispatcher, session, _ = build()
    bad = call("echo", '{"metric": "x", "year": 2023}')

    results = [dispatcher.execute(bad, session) for _ in range(MAX_CONSECUTIVE_INVALID + 1)]

    assert [r.error.retryable for r in results] == [True, True, False]


def test_valid_call_resets_invalid_streak():
    dispatcher, session, _ = build()
    dispatcher.execute(call("echo", '{"metric": "x", "year": 2023}'), session)

    dispatcher.execute(call("echo", '{"metric": "roe_weighted", "year": 2023}'), session)

    assert session.invalid_streaks["echo"] == 0


def test_empty_arguments_mean_empty_object():
    dispatcher, session, _ = build()

    result = dispatcher.execute(call("echo", ""), session)

    assert result.error.code == "invalid_arguments"  # 空参数按 {} 校验，缺必填字段
    assert "metric" in result.error.message


def test_tool_exception_and_timeout_become_structured_errors():
    dispatcher, session, _ = build()

    crashed = dispatcher.execute(call("boom", "{}"), session)
    timed_out = dispatcher.execute(call("slow", "{}"), session)

    assert crashed.error.code == "tool_error" and "数据库不可用" in crashed.error.message
    assert timed_out.error.code == "timeout"
