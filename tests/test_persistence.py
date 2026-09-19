"""trace 与会话持久化。"""

import json
import shutil
from pathlib import Path

import pytest

from harness.contracts import ModelReply, ToolCall, ToolResult, Usage
from harness.events import FanOut, JsonlTrace, emit
from harness.session import Session, SessionStore
from tests.fakes import ListSink

TMP = Path(__file__).resolve().parent / "_tmp_persistence"


@pytest.fixture
def tmp_dir():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    yield TMP
    shutil.rmtree(TMP, ignore_errors=True)


def sample_session() -> Session:
    session = Session(id="s1", profile="constrained", enabled_tools=frozenset({"b", "a"}))
    session.append_user("问题")
    call = ToolCall(id="call_1", name="a", arguments="{}")
    session.append_assistant(ModelReply(text="", tool_calls=(call,), reasoning="想一想"))
    session.append_tool("call_1", ToolResult.success({"x": 1}))
    session.plan = [{"id": "1", "text": "查数", "status": "in_progress"}]
    session.usage = Usage(prompt_tokens=10, completion_tokens=2, cache_hit_tokens=8)
    return session


def test_trace_appends_one_json_line_per_event(tmp_dir):
    trace, sink = JsonlTrace(tmp_dir / "traces"), ListSink()
    session = Session(id="s1", profile="t", parent_id="p0")

    for step in range(3):
        emit(FanOut(trace, sink), session, "tool_started", step=step)

    lines = trace.path_of("p0").read_text(encoding="utf-8").splitlines()  # 子会话写进主会话的文件
    events = [json.loads(line) for line in lines]
    assert [e["seq"] for e in events] == [1, 2, 3]
    assert events[0]["parent_session_id"] == "p0" and events[2]["payload"] == {"step": 2}
    assert len(sink.events) == 3


def test_emit_without_sink_is_noop():
    emit(None, Session(id="s", profile="t"), "tool_started")


def test_session_round_trip_keeps_messages_reasoning_and_plan(tmp_dir):
    store = SessionStore(tmp_dir / "sessions.db")
    original = sample_session()

    store.save(original, status="completed", stop_reason="completed")
    loaded = store.load("s1")

    assert loaded.messages == original.messages
    assert loaded.messages[1]["reasoning_content"] == "想一想"
    assert loaded.plan == original.plan and loaded.usage == original.usage
    assert loaded.enabled_tools == frozenset({"a", "b"})


def test_saving_again_replaces_messages(tmp_dir):
    store = SessionStore(tmp_dir / "sessions.db")
    session = sample_session()
    store.save(session)

    session.append_user("追问")
    store.save(session)

    assert len(store.load("s1").messages) == 4


def test_loading_unknown_session_raises(tmp_dir):
    with pytest.raises(KeyError):
        SessionStore(tmp_dir / "sessions.db").load("missing")
