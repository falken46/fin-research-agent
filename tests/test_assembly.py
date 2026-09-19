"""组装与命令行。用假模型，不触网，不依赖真实快照。"""

import json
import shutil
from pathlib import Path

import pytest

from cli import estimate_cost
from domain.assembly import build, new_session
from tests.fakes import ScriptedModel, text_reply

TMP = Path(__file__).resolve().parent / "_tmp_assembly"


@pytest.fixture
def runtime():
    shutil.rmtree(TMP, ignore_errors=True)
    yield TMP
    shutil.rmtree(TMP, ignore_errors=True)


def test_bundle_registers_builtin_and_query_tools(runtime):
    bundle = build(model=ScriptedModel([]), runtime_dir=runtime)
    names = bundle.agent.registry.names()

    assert {"list_stocks", "query_financials", "load_skill", "todo_write"} <= set(names)
    assert set(bundle.profile.tools) <= set(names)  # profile 里的工具都已注册
    assert "- valuation_percentile:" in bundle.agent.system_prompt
    assert len(bundle.prompt_version) == 12


def test_session_takes_budget_and_tools_from_profile(runtime):
    session = new_session(build(model=ScriptedModel([]), runtime_dir=runtime))

    assert session.budget.max_turns == 15 and "query_financials" in session.enabled_tools
    assert session.profile == "constrained"


def test_run_writes_trace_and_session(runtime):
    bundle = build(model=ScriptedModel([text_reply("你好")]), runtime_dir=runtime)
    session = new_session(bundle)

    result = bundle.agent.run(session, "hi")

    lines = bundle.trace.path_of(session.id).read_text("utf-8").splitlines()
    events = [json.loads(line) for line in lines]
    assert result.succeeded and events[0]["type"] == "session_start"
    assert (runtime / "sessions.db").exists()


def test_cost_is_estimated_from_trace_with_actual_model(runtime):
    runtime.mkdir(parents=True)
    trace = runtime / "t.jsonl"
    event = {"type": "model_response", "ts": "2026-09-19T10:00:00+08:00",  # 周六，空闲时段
             "payload": {"model": "deepseek-flash", "usage": {
                 "prompt_tokens": 1_000_000, "completion_tokens": 0, "cache_hit_tokens": 0}}}
    trace.write_text(json.dumps(event) + "\n", encoding="utf-8")

    amount, currency = estimate_cost(trace)

    assert currency == "CNY" and amount == pytest.approx(1.0)
