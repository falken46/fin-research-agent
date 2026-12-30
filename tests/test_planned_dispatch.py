"""用合成公司检验子任务格式、原始交接与计划派发。"""

import pytest

from domain.annual_selection import _same_child_row, parse_selection
from tests.test_annual_selection import QUESTION

ROW = '{"code":"900011","A":2021,"left":-1.20,"right":13.00}'


@pytest.mark.parametrize(
    "text",
    [
        ROW,
        ROW.replace("-1.20", "-1.2"),
        ROW.replace("13.00", "13"),
        ROW.replace('"900011"', "900011"),
        '{"right":13.00, "code":900011, "left":-1.2, "A":2021}',
    ],
)
def test_value_preserving_child_formats(text):
    assert _same_child_row(text, ROW, parse_selection(QUESTION))


@pytest.mark.parametrize(
    "text",
    [
        ROW.replace('"900011"', "11"),
        ROW.replace("900011", "900022"),
        ROW.replace('"900011"', "900011.0"),
        ROW.replace("2021", "2022"),
        ROW.replace("2021", "2021.0"),
        ROW.replace("13.00", '"13"'),
        ROW.replace("13.00", "13.001"),
        ROW.replace("13.00", "NaN"),
        ROW.replace("13.00", "Infinity"),
        ROW.replace("13.00", "true"),
        ROW.replace("13.00", "null"),
        ROW.replace("13.00", "13.00," + '"right":13.00'),
        ROW.replace("13.00", "13.00," + '"extra":42'),
        ROW.replace('"left":-1.20,"right":13.00', '"left":13.00,"right":-1.20'),
        ROW.replace('"left":-1.20,', ""),
        "prefix " + ROW,
        "[]",
    ],
)
def test_invalid_handoff_is_not_rounded_or_repaired(text):
    assert not _same_child_row(text, ROW, parse_selection(QUESTION))


def test_missing_leading_zeroes_are_not_inferred():
    assert not _same_child_row(
        ROW.replace('"900011"', "1234"), ROW.replace("900011", "001234"), parse_selection(QUESTION)
    )


DIRECT = (
    QUESTION.replace(
        "使用 spawn_subagent 拆分", "第一轮同时发出两个独立的 spawn_subagent，每家公司一个，分别查"
    )
    .replace(
        "只用 query_financials。", "只用 query_financials，按顺序查询两次，每次只查当步的一个字段。"
    )
    .replace("净利润(net_income)", "归母净利润(net_profit_parent)")
)


def test_task_compiler_rejects_scope_or_count_drift():
    from domain.annual_selection import planned_dispatch
    from harness.session import Session

    root = Session(
        id="parent", profile="test", enabled_tools=frozenset({"spawn_subagent", "query_financials"})
    )
    root.append_user(DIRECT)
    calls = planned_dispatch(root)
    assert [c.name for c in calls] == ["spawn_subagent", "spawn_subagent"]
    assert "900011" in calls[0].arguments and "900022" not in calls[0].arguments
    assert all("net_profit_parent" in c.arguments and "gross_margin" in c.arguments for c in calls)
    for q in [
        QUESTION,
        DIRECT.replace("两次", "三次"),
        DIRECT.replace("同时", "不要同时"),
        DIRECT.replace("较早", "较晚"),
        DIRECT.replace("900022", "900011"),
    ]:
        root.messages[0]["content"] = q
        assert not planned_dispatch(root)
    root.messages[0]["content"] = DIRECT
    root.enabled_tools = frozenset({"spawn_subagent"})
    assert not planned_dispatch(root)


@pytest.mark.parametrize("adjust", [False, True])
def test_planned_queue_survives_restart_without_paid_parent(tmp_path, monkeypatch, adjust):
    import json
    import re
    from dataclasses import replace

    from domain.assembly import build, new_session
    from harness.contracts import ToolResult
    from harness.progress import LoopProgress
    from harness.resume import runtime_key
    from tests.fakes import call_reply
    from tests.test_parallel_subagents import Interrupted

    class Queries:
        def __init__(self):
            self.requests = []

        def complete(self, *, system, messages, tools):
            assert len(messages) == 1 and len(tools) == 1
            code, y1, y2, metric = re.search(
                r"公司 (\d+) 的 (\d+) 至 (\d+) 年（含两端）的唯一字段 (\w+)", messages[0]["content"]
            ).groups()
            self.requests.append((code, metric))
            return call_reply(
                (
                    "query_financials",
                    json.dumps(
                        dict(codes=[code], metrics=[metric], start_year=int(y1), end_year=int(y2))
                    ),
                )
            )

    model = Queries()
    bundle = build(
        model=model,
        runtime_dir=tmp_path,
        guided_selection=True,
        parallel_subagents=2,
        plan_dispatch=True,
        adjust_parent_reserve=adjust,
    )
    a = bundle.agent

    def fetch(args, ctx):
        code = args.codes[0]
        metric = args.metrics[0]
        vals = [1, 8, 8] if metric == "net_profit_parent" else [2.255, 10.995 + (code == "900022")]
        return ToolResult.success(
            {
                "rows": [
                    {"report_date": f"{args.start_year + i}-12-31", "code": code, metric: v}
                    for i, v in enumerate(vals)
                ],
                "fields": {metric: {"unit": "percent"}},
            }
        )

    tool = a.registry.get("query_financials")
    monkeypatch.setitem(a.registry._specs, tool.name, replace(tool, handler=fetch))
    s = new_session(bundle)
    s.budget.max_session_tokens = 21000
    s.enabled_tools = frozenset({"spawn_subagent", "query_financials"})
    original = LoopProgress.save

    def cut(progress, phase, **kw):
        original(progress, phase, **kw)
        if phase == "tools_pending" and not progress.session.parent_id:
            raise Interrupted

    with monkeypatch.context() as patch:
        patch.setattr(LoopProgress, "save", cut)
        with pytest.raises(Interrupted):
            a.run(s, DIRECT)
    assert not model.requests
    held = a.store.load(s.id)
    assert held.budget.used_tokens == 0 and held.execution.tool_ids == ("plan_1", "plan_2")
    assert runtime_key(a, s, []) != runtime_key(replace(a, first_dispatch=None), s, [])
    assert runtime_key(a, s, []) != runtime_key(replace(a, adjust_parent_reserve=not adjust), s, [])
    result = a.resume(s.id)
    assert result.stop_reason == "completed" and json.loads(result.answer)["higher"] == "900022"
    assert a.resume(s.id) == result
    assert len(set(model.requests)) == len(model.requests) == 4
    log = [json.loads(k) for k in bundle.trace.path_of(s.id).read_text("utf8").splitlines()]
    assert not any(t["type"] == "model_request" and t["session_id"] == s.id for t in log)
    [allocation] = [
        t["payload"]
        for t in log
        if t["type"] == "budget_action" and t["payload"]["action"] == "allocation"
    ]
    assert allocation["reserve"] == (768 if adjust else allocation["original"])
    assert sum(allocation["quotas"]) + allocation["reserve"] == 21000
