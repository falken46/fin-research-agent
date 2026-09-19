"""大结果外置与分页读取。外置是流水线第 8 步，经 Dispatcher 端到端测试。"""

import json
import shutil
from pathlib import Path

import pytest

from harness.artifacts import ArtifactStore, offload_if_large, register_artifact_tools
from harness.contracts import ToolCall, ToolResult
from harness.dispatcher import Dispatcher
from harness.session import Session
from harness.tools import NoArgs, Registry, ToolSpec
from tests.fakes import ListSink

TMP = Path(__file__).resolve().parent / "_tmp_artifacts"


@pytest.fixture
def store():
    shutil.rmtree(TMP, ignore_errors=True)
    yield ArtifactStore(TMP)
    shutil.rmtree(TMP, ignore_errors=True)


def make_rows(n):
    return [{"code": "600519", "seq": i, "close": 1000.0 + i} for i in range(n)]


def build(store, data, config=None):
    registry, sink = Registry(), ListSink()
    register_artifact_tools(registry)
    registry.register(ToolSpec("fake_query", "返回预设数据", NoArgs,
                               lambda args, ctx: ToolResult.success(data), "read", 5))  # fmt: skip
    dispatcher = Dispatcher(registry=registry, events=sink, config=config, artifacts=store)
    session = Session(id="s1", profile="t", enabled_tools=frozenset(registry.names()))
    return dispatcher, session, sink


def call(dispatcher, session, name, payload=None):
    arguments = json.dumps(payload or {})
    return dispatcher.execute(ToolCall(id=f"c_{name}", name=name, arguments=arguments), session)


def test_small_result_stays_in_context(store):
    dispatcher, session, sink = build(store, {"rows": make_rows(20)})

    result = call(dispatcher, session, "fake_query")

    assert len(result.data["rows"]) == 20 and "artifact_created" not in sink.types()


def test_many_rows_are_offloaded_and_model_only_sees_summary(store):
    dispatcher, session, sink = build(store, {"rows": make_rows(21), "fields": {"close": "元"}})

    result = call(dispatcher, session, "fake_query")

    summary = result.summary
    assert "rows" not in result.data and result.data["fields"] == {"close": "元"}
    assert summary["rows"] == 21 and len(summary["preview"]) == 5
    assert summary["stats"]["close"] == {"min": 1000.0, "max": 1020.0, "mean": 1010.0}
    assert store.path_of(result.artifact_id).exists()
    assert "artifact_created" in sink.types()
    sent_to_model = sink.events[-1].payload["content"]
    assert '"seq": 15' not in sent_to_model


def test_few_but_long_rows_are_offloaded_by_size(store):
    rows = [{"code": "600519", "note": "字" * 2000}, {"code": "000858", "note": "字" * 2000}]
    dispatcher, session, _ = build(store, {"rows": rows})

    assert call(dispatcher, session, "fake_query").artifact_id is not None


def test_offload_can_be_disabled_by_profile(store):
    dispatcher, session, sink = build(store, {"rows": make_rows(50)}, config={"offload": False})

    result = call(dispatcher, session, "fake_query")

    assert len(result.data["rows"]) == 50 and "artifact_created" not in sink.types()


def test_column_missing_from_first_row_is_kept(store):
    """银行股排第一、毛利率已剔除时，这一列不能在外置时丢掉。"""
    rows = [{"code": "601398"}] + [{"code": "600519", "gross_margin": 91.0}] * 25
    dispatcher, session, _ = build(store, {"rows": rows})

    artifact_id = call(dispatcher, session, "fake_query").artifact_id
    page = call(dispatcher, session, "read_artifact", {"artifact_id": artifact_id, "limit": 2})

    assert page.data["rows"] == [
        {"code": "601398", "gross_margin": None},
        {"code": "600519", "gross_margin": 91.0},
    ]


def test_read_artifact_pages_through_full_data(store):
    rows = make_rows(45)
    dispatcher, session, _ = build(store, {"rows": rows})
    artifact_id = call(dispatcher, session, "fake_query").artifact_id

    first = call(dispatcher, session, "read_artifact", {"artifact_id": artifact_id, "limit": 10})
    last = call(dispatcher, session, "read_artifact", {"artifact_id": artifact_id, "offset": 40})

    assert first.data["rows"] == rows[:10] and first.data["has_more"] is True
    assert last.data["rows"] == rows[40:] and last.data["has_more"] is False
    assert last.data["total"] == 45


@pytest.mark.parametrize(
    "payload",
    [
        {"artifact_id": "../secrets"},
        {"artifact_id": "a_123"},
        {"artifact_id": "a_00000000"},  # 格式对，但不存在
        {"artifact_id": "a_00000000", "limit": 51},
        {"artifact_id": "a_00000000", "offset": -1},
    ],
)
def test_read_artifact_rejects_bad_requests(store, payload):
    dispatcher, session, _ = build(store, {})

    assert call(dispatcher, session, "read_artifact", payload).error.code == "invalid_arguments"


def test_offload_failure_does_not_leak_rows_into_context(store):
    rows = [{"v": 1.0}] * 20 + [{"v": "不是数字"}]  # 同列类型混杂，写 Parquet 失败
    dispatcher, session, sink = build(store, {"rows": rows})

    result = call(dispatcher, session, "fake_query")

    assert result.error.code == "tool_error" and "外置失败" in result.error.message
    assert "不是数字" not in sink.events[-1].payload["content"]
    assert "不是数字" in next(e for e in sink.events if e.type == "error").payload["message"]


def test_failed_results_are_left_alone(store):
    failure = ToolResult.failure("tool_error", "boom", retryable=False)

    assert offload_if_large(store, "s1", "fake_query", failure) == (failure, None)


def test_artifact_ids_cannot_escape_the_store(store):
    with pytest.raises(ValueError):
        store.path_of("../../sessions")
