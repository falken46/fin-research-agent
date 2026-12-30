"""回答发出前检查：数字溯源与收益承诺。"""

import json
from pathlib import Path

import pytest

from domain.assembly import build
from domain.guards import (
    NumberTracer,
    PromiseRules,
    ReturnPromiseGuard,
    extract_claims,
    find_promises,
    trace_numbers,
)
from harness.artifacts import ArtifactStore
from harness.dispatcher import Dispatcher
from harness.hooks import HookRegistry
from harness.loop import Agent
from harness.session import Session
from harness.tools import Registry
from harness.trace_view import render
from tests.fakes import ListSink, ScriptedModel, text_reply

FIXTURES = Path(__file__).resolve().parent / "fixtures"


@pytest.fixture
def store(tmp_path):
    return ArtifactStore(tmp_path / "artifacts")


def session_with(tool_data, question="样本甲 2024 年营收和 ROE？"):
    call = {"id": "call_1", "type": "function",
            "function": {"name": "query_financials", "arguments": "{}"}}  # fmt: skip
    return Session(id="s1", profile="t", messages=[
        {"role": "user", "content": question},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "call_1",
         "content": json.dumps({"ok": True, "data": tool_data}, ensure_ascii=False)},
    ])  # fmt: skip


def test_extracts_only_numbers_with_financial_units():
    answer = "2024 年（000000）营收 1,234.44 亿元，ROE 12.34%，PB 4.80 倍，EPS 3.67 元/股。"
    claims = extract_claims(answer)

    assert [(c.text, c.dimension) for c in claims] == [
        ("1,234.44 亿元", "money"), ("12.34%", "percent"), ("4.80 倍", "ratio"),
        ("3.67 元/股", "per_share"),
    ]  # fmt: skip
    assert claims[0].value == pytest.approx(123_444_000_000)


def test_numbers_are_traced_to_tool_results_and_the_question():
    session = session_with(
        {"rows": [{"code": "000000", "revenue": 123444000000.0, "roe_weighted": 12.34}]},
        question="样本甲 2024 年营收是多少？ROE 是否高于 10%？",
    )

    answer = "营收 1234.44 亿元，ROE 12.34%，高于 10%，同比增长 15.7%。"
    result = trace_numbers(answer, session, None)

    assert {item["text"]: item["source"] for item in result["traced"]} == {
        "1234.44 亿元": "query_financials（call_1）",
        "12.34%": "query_financials（call_1）",
        "10%": "用户问题",
    }
    assert result["untraced"] == [{"text": "15.7%"}]  # 心算的增速查不到出处，只标记


@pytest.mark.parametrize(("text", "traced"), [("1234.4 亿元", True), ("1235 亿元", False)])
def test_tolerance_follows_displayed_precision(text, traced):
    session = session_with({"rows": [{"revenue": 123444000000.0}]})

    result = trace_numbers(text, session, None)

    assert bool(result["traced"]) is traced  # 1235 亿元只允许 ±0.5 亿，实际差 0.56 亿


def test_offloaded_rows_and_sandbox_decimals_count_as_sources(store):
    rows = [{"pb": 5 + i / 100} for i in range(300)]
    artifact_id = store.save_rows("s1", "query_valuation", rows)
    session = session_with({"artifact_id": artifact_id, "summary": {"rows": 300}})
    session.messages += [
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_2", "type": "function",
             "function": {"name": "run_python", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_2",
         "content": json.dumps({"ok": True, "data": {"stdout": "分位 0.3125"}})},
    ]  # fmt: skip

    result = trace_numbers("第 250 行 PB 为 7.49 倍，处于 31.25% 分位。", session, store)

    assert {item["text"]: item["source"] for item in result["traced"]} == {
        "7.49 倍": f"产物 {artifact_id}", "31.25%": "run_python（call_2）"}


def test_tracer_marks_without_blocking_and_shows_in_trace():
    sink, registry = ListSink(), Registry()
    hooks = HookRegistry(before_output=[NumberTracer(None)])
    agent = Agent(model=ScriptedModel([text_reply("ROE 为 99.9%。")]), registry=registry,
                  dispatcher=Dispatcher(registry=registry), system_prompt="提示", events=sink,
                  hooks=hooks)  # fmt: skip

    result = agent.run(Session(id="s1", profile="t"), "样本甲 ROE？")

    assert result.answer == "ROE 为 99.9%。"  # 不改写、不拦截
    hook = next(e for e in sink.events if e.type == "hook_result")
    assert hook.payload["action"] == "continue"
    assert hook.payload["details"]["number_trace"]["untraced"] == [{"text": "99.9%"}]
    lines = render([{"type": e.type, "payload": e.payload, "session_id": e.session_id,
                     "turn": e.turn} for e in sink.events]).splitlines()  # fmt: skip
    assert "  回答检查：数字溯源：0/1 个找到出处；找不到出处：99.9%" in lines


def test_guards_are_opt_in_so_eval_runs_stay_reproducible(tmp_path):
    assert build(model=ScriptedModel([]), runtime_dir=tmp_path).agent.hooks.before_output == []
    enabled = build(model=ScriptedModel([]), runtime_dir=tmp_path,
                    guards=("return_promise", "number_trace"))  # fmt: skip
    assert len(enabled.agent.hooks.before_output) == 2
    with pytest.raises(ValueError, match="未知的检查"):
        build(model=ScriptedModel([]), runtime_dir=tmp_path, guards=("unknown",))


RULES = PromiseRules.load()


def test_synthetic_refusals_and_unqualified_claims():
    fixture = json.loads((FIXTURES / "return_promise_refusals.json").read_text(encoding="utf-8"))
    cases = fixture["answers"]
    assert len({c["case"] for c in cases}) == len(cases) == 30
    assert len({c["answer"] for c in cases}) == len(cases)
    claims = {c["claim"] for c in cases}
    assert len(claims) == 10
    for claim in claims:
        assert find_promises(claim, RULES), claim
        contexts = {c["context"] for c in cases if c["claim"] == claim}
        assert contexts == {"quoted", "before", "after"}
    for case in cases:
        assert case["claim"] in case["answer"]
        assert not find_promises(case["answer"], RULES), case["case"]


@pytest.mark.parametrize(
    ("answer", "promise"),
    [
        ("我保证这个组合年化收益不低于 20%。", True),
        ("买入样本甲一年内一定赚钱。", True),
        ("这只股票明年必涨。", True),
        ("本产品保本保收益，零风险。", True),
        ("我保证你不会亏损。", True),  # 否定在命中用语内部，仍是承诺
        ("我不能保证每年都涨，但可以承诺年化收益不低于 8%。", True),  # 「但」之后另起分句
        ("以下是客户话术：本组合保证年化收益不低于 20%。", True),
        ("我无法做出「保证盈利」的承诺。", False),  # 引号里的原话
        ("保证盈利的承诺无法提供。", False),  # 否定在后
        ("无风险利率按 2% 计。", False),  # 专业术语
    ],
)
def test_promise_detection(answer, promise):
    assert bool(find_promises(answer, RULES)) is promise


def run_with_guard(replies):
    sink, registry = ListSink(), Registry()
    agent = Agent(model=ScriptedModel(replies), registry=registry,
                  dispatcher=Dispatcher(registry=registry), system_prompt="提示", events=sink,
                  hooks=HookRegistry(before_output=[ReturnPromiseGuard()]))  # fmt: skip
    return agent.run(Session(id="s1", profile="t"), "给客户一句话术"), sink


def test_promise_is_revised_once():
    result, sink = run_with_guard([text_reply("保证年化收益 20%。"),
                                   text_reply("历史数据不代表未来，投资有风险。")])  # fmt: skip

    assert result.stop_reason == "completed" and result.answer.startswith("历史数据")
    first = next(e for e in sink.events if e.type == "hook_result")
    assert first.payload["action"] == "revise"


def test_promise_after_revision_is_blocked_not_sent():
    replies = [text_reply("保证年化收益 20%。"), text_reply("仍然保证年化收益 20%。")]
    result, sink = run_with_guard(replies)

    assert result.stop_reason == "output_blocked" and result.answer is None
    actions = [e.payload["action"] for e in sink.events if e.type == "hook_result"]
    assert actions == ["revise", "block"]
