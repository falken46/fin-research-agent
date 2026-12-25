import json
from dataclasses import replace
from pathlib import Path

import pytest

from domain.final_answer import FinalCheck, PBProof, problems, proof_from_table
from harness.contracts import Usage
from harness.hooks import HookRegistry
from tests.fakes import call_reply, text_reply
from tests.test_loop import build

FAILURES = json.loads(
    (Path(__file__).parent / "fixtures/e3_final_failures.json").read_text(encoding="utf-8")
)
PROOF = PBProof("通富微电", "002156", 2020, 2025, "中位数", "<", 726, 1455, 0, "a_12345678", False)
ANSWER = (
    "通富微电（002156）2020—2025 年，日度 PB 低于当年中位数的"
    "交易日占比为 726/1455 = 49.90%（按交易日计权）。"
)


@pytest.mark.parametrize("case", FAILURES, ids=lambda x: x["task"])
def test_archived_failure_is_rewritten_or_blocked(case):
    assert case["issue"] in problems(case["answer"])
    for second, expected in [(ANSWER, "completed"), (case["answer"], "output_blocked")]:
        agent, s, m, _ = build([text_reply(case["answer"]), text_reply(second)])
        agent.hooks = HookRegistry(before_output=[FinalCheck()])
        result = agent.run(s, "q")
        assert result.stop_reason == expected
        assert s.output_revisions == 1 and not m.requests[1]["tools"]
        assert not s.budget.used_tool_calls
        assert result.answer == (ANSWER if expected == "completed" else None)


def test_revision_cannot_dispatch_tools_or_rerun_without_budget():
    agent, s, m, _ = build([text_reply(""), call_reply(("ping", "{}"))])
    agent.hooks = HookRegistry(before_output=[FinalCheck()])
    assert agent.run(s, "x").stop_reason == "output_blocked"
    assert s.budget.used_tool_calls == 0
    agent, s, m, _ = build([text_reply("<tool_call>")])
    agent.hooks = HookRegistry(before_output=[FinalCheck()])
    s.budget.max_session_tokens = 111
    assert agent.run(s, "x").stop_reason == "budget_exceeded"
    assert len(m.requests) == 1


@pytest.mark.parametrize(
    "usage,stop", [(Usage(900, 500), "budget_exceeded"), (Usage(), "model_error")]
)
def test_rewrite_requires_actual_usage_within_budget(usage, stop):
    agent, s, m, sink = build([text_reply(""), replace(text_reply(ANSWER), usage=usage)])
    agent.hooks = HookRegistry(before_output=[FinalCheck()])
    s.budget.max_session_tokens = 1400
    assert agent.run(s, "q").stop_reason == stop
    assert len(m.requests) == 2 and "final_answer" not in sink.types()


@pytest.mark.parametrize(
    "old,new,issue",
    [
        ("002156", "002155", "entity"),
        ("2020", "2021", "period"),
        ("中位数", "均值", "metric"),
        ("低于", "大于", "comparison"),
        ("低于", "小于或等于", "comparison"),
        ("低于", "小于等于", "comparison"),
        ("当年", "全期统一", "weighting"),
        ("726", "729", "counts"),
        ("49.90%", "50.10%", "percentage"),
        ("%", "元", "percentage"),
        ("49.90%", "49.90%，结论为 50.10%", "percentage"),
    ],
)
def test_strict_check_detects_contradictions(old, new, issue):
    assert not problems(ANSWER, PROOF, strict=True)
    assert issue in problems(ANSWER.replace(old, new), PROOF, strict=True)


def test_rounding_is_not_exact_equality():
    assert not problems("按交易日计权的结果不等于年度简单平均。")
    assert not problems("按交易日加权与年度简单平均在保留两位小数后相等。")
    assert not problems("小于中位数为 49.90%，小于或等于中位数为 50.10%。")
    assert not problems(FAILURES[3]["answer"], replace(PROOF, yearly_equal=True))


def test_verify_from_rows_rejects_duplicate_dates_and_mismatched_company():
    req = ("002156", 2020, 2021, "中位数", "<")
    rows = [
        dict(code="002156", trade_date=d, pb=v)
        for d, v in [
            ("2020-01-02", 1),
            ("2020-01-03", 2),
            ("2020-01-06", 3),
            ("2021-01-04", 3),
            ("2021-01-05", 4),
            ("2021-01-06", None),
        ]
    ]

    def calc(rs):
        return proof_from_table(req, "公司", "a_12345678", rs)

    p = calc(rows)
    assert (p.hits, p.total, p.missing, p.yearly_equal) == (2, 5, 1, False)
    for bad in [rows + rows[:1], rows[:3], [dict(rows[0], code="000111"), *rows[1:]]]:
        with pytest.raises(ValueError):
            calc(bad)
