"""E3.2 就绪预算回归。复现两个取数后的余额与计算后仍有计划更新的状态。"""

import json

import pytest

from harness.budget_stages import schema_chars
from harness.context import validate_messages
from harness.contracts import ToolCall, ToolResult
from harness.ready_policy import ReadyControl, ReadyPolicy
from tests.test_loop import build

Q = "样例公司（000123）在 2019-01-01 至 2020-12-31 的日度 PB 与后复权收盘价按日期内连接。"
NAMES = (
    "query_valuation",
    "query_prices",
    "load_skill",
    "todo_write",
    "todo_update",
    "run_python",
    "submit_answer",
)
TOOLS = [{"function": {"name": x}} for x in NAMES]


def setup(balance, family="join"):
    agent, s, _, sink = build([])
    s.append_user(Q)
    s.turn = 2
    s.budget.max_session_tokens = balance
    ctl = ReadyControl(
        policy=ReadyPolicy("C", "submit_answer", "run_python", family=family),
        tools=TOOLS,
        events=sink,
    )
    return ctl, s, agent.dispatcher


def returned(
    ctl, kind="query_valuation", aid="a_00000000", truncated=False, code="000123", metric=None
):
    col = metric or ("pb" if kind == "query_valuation" else "close_hfq")
    call = ToolCall(
        "t",
        kind,
        json.dumps(
            dict(codes=[code], metrics=[col], start_date="2019-01-01", end_date="2020-12-31")
        ),
    )
    ctl.observe(
        call,
        ToolResult.success(
            dict(fields={col: {}}, names={code: "样例公司"}, truncated=truncated),
            artifact_id=aid,
            summary={"rows": 487},
        ),
    )


def sandbox(ids):
    return ToolCall("r", "run_python", json.dumps(dict(code="print(42)", inputs=ids)))


@pytest.mark.parametrize("left", [12246, 17855])
def test_two_returned_artifacts_unlock_compute_then_submit(left):
    ctl, s, d = setup(left)
    prefix = schema_chars(TOOLS) + 2200
    s.turn = 1
    assert ctl.prepare(s, prefix, d)
    returned(ctl)
    returned(ctl, "query_prices", "a_00000001")
    s.append_user("<budget>" + "x" * 24000 + "</budget>")
    s.turn = 3
    assert ctl.prepare(s, prefix, d) and not ctl.limited
    assert ctl.stage == "compute" and not validate_messages(s.messages)
    assert ctl.refusal(s, sandbox(["a_00000000"]))
    assert ctl.refusal(s, sandbox(["a_00000001", "a_00000001"]))
    ids = ["a_00000000", "a_00000001"]
    run = sandbox(ids)
    assert not ctl.refusal(s, run)
    ctl.observe(run, ToolResult.success({"stdout": "42", "stdout_truncated": False}))
    submit = ToolCall("s", "submit_answer", '{"status":"answered"}')
    assert ctl.refusal(s, submit)
    s.turn += 1
    assert ctl.prepare(s, prefix, d) and ctl.limited
    assert not ctl.refusal(s, submit)
    assert ctl.refusal(s, ToolCall("u", "todo_update", "{}"))


@pytest.mark.parametrize(
    "bad", [dict(truncated=True), dict(code="000456"), dict(metric="close"), dict(aid="a_00000000")]
)
def test_unready_or_duplicate_source_cannot_compute(bad):
    ctl, s, d = setup(21000)
    assert ctl.prepare(s, 1100, d)
    returned(ctl)
    kwargs = dict(aid="a_00000001")
    kwargs.update(bad)
    returned(ctl, "query_prices", **kwargs)
    s.turn += 1
    assert ctl.prepare(s, 1100, d) and ctl.stage == "fetch"
    assert ctl.refusal(s, sandbox(["a_00000000", "a_00000001"]))
    assert any(t["function"]["name"] == "query_prices" for t in ctl.exploration_tools)


@pytest.mark.parametrize("left,turns,calls", [(1500, 5, 3), (20000, 2, 3), (20000, 4, 1)])
def test_no_compute_unless_all_budgets_fit(left, turns, calls):
    ctl, s, d = setup(left)
    ctl.prepare(s, 1100, d)
    returned(ctl)
    returned(ctl, "query_prices", "a_00000001")
    s.turn = s.budget.max_turns - turns + 1
    s.budget.used_tool_calls = s.budget.max_tool_calls - calls
    assert not ctl.prepare(s, 1100, d) or ctl.limited
    assert ctl.refusal(s, sandbox(["a_00000000", "a_00000001"]))


def test_successful_single_table_computation_skips_more_planning():
    ctl, s, d = setup(13778, "pb")
    ctl.prepare(s, 1500, d)
    returned(ctl)
    s.turn += 1
    assert ctl.prepare(s, 1500, d) and ctl.stage == "compute"
    ctl.observe(sandbox(["a_00000000"]), ToolResult.success({"stdout": "42"}))
    s.turn += 1
    assert ctl.prepare(s, 1500, d) and ctl.limited
    assert ctl.stage == "submit"
    assert ctl.refusal(s, ToolCall("x", "todo_update", "{}"))
