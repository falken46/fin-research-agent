"""单步工具混发的受限恢复。"""

import pytest

from harness.request_view import StepRequest
from tests.fakes import call_reply
from tests.test_planned_dispatch import DIRECT


@pytest.mark.parametrize("extra", ["spawn_subagent", "query_financials", "send_email"])
def test_mixed_reissue_scope(extra):
    from dataclasses import replace

    step = StepRequest("", "query_financials", {"year": 2023})
    right = ("query_financials", '{"year":2023}')
    assert not step.can_reissue(call_reply((extra, "{}"), right))
    mixed = call_reply(("load_skill", "{}"), right)
    assert step.can_reissue(mixed)
    assert not step.can_reissue(
        call_reply(("load_skill", "{}"), ("query_financials", '{"year":2022}'))
    )
    assert not step.can_reissue(replace(mixed, finish_reason="length"))
    assert not step.can_reissue(
        replace(mixed, tool_calls=(mixed.tool_calls[0], replace(mixed.tool_calls[1], id="call_0")))
    )


@pytest.mark.parametrize(
    ("enabled", "repeat", "cut"),
    [(True, False, True), (True, False, False), (True, True, False), (False, False, False)],
)
def test_mixed_step_is_charged_and_at_most_once(tmp_path, monkeypatch, enabled, repeat, cut):
    executed = []

    import json
    import re
    from dataclasses import replace

    from domain.assembly import build, new_session
    from harness.contracts import ToolResult
    from harness.progress import LoopProgress
    from harness.resume import runtime_key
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
            query = (
                "query_financials",
                json.dumps(
                    dict(codes=[code], metrics=[metric], start_year=int(y1), end_year=int(y2))
                ),
            )
            if (
                code == "900011"
                and metric == "net_profit_parent"
                and (repeat or self.requests.count((code, metric)) == 1)
            ):
                return call_reply(("load_skill", "{}"), query)
            return call_reply(query)

    model = Queries()
    bundle = build(
        model=model,
        runtime_dir=tmp_path,
        guided_selection=True,
        parallel_subagents=2,
        plan_dispatch=True,
        retry_mixed_step=enabled,
        wait_for_sibling=True,
    )
    a = bundle.agent

    def fetch(args, ctx):
        code = args.codes[0]
        metric = args.metrics[0]
        executed.append((code, metric))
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
    assert runtime_key(a, s, []) != runtime_key(replace(a, retry_mixed_step=not enabled), s, [])
    assert runtime_key(a, s, []) != runtime_key(replace(a, wait_for_sibling=False), s, [])
    if cut:
        original = LoopProgress.save

        def interrupt(progress, phase, **kw):
            original(progress, phase, **kw)
            if (
                phase == "ready"
                and progress.session.parent_id
                and progress.session.turn == 1
                and progress.session.budget.used_tool_calls == 0
            ):
                raise Interrupted

        with monkeypatch.context() as patch:
            patch.setattr(LoopProgress, "save", interrupt)
            with pytest.raises(Interrupted):
                a.run(s, DIRECT)
        result = a.resume(s.id)
    else:
        result = a.run(s, DIRECT)
    assert a.resume(s.id) == result
    assert (result.stop_reason == "completed") == bool(enabled and not repeat)
    assert model.requests.count(("900011", "net_profit_parent")) == 1 + int(enabled)
    assert executed.count(("900011", "net_profit_parent")) == int(enabled and not repeat)
    assert len(executed) == len(set(executed))
    assert a.store.load(s.id).budget.used_tokens == len(model.requests) * 110
    events = [
        json.loads(line) for line in bundle.trace.path_of(s.id).read_text("utf8").splitlines()
    ]
    assert sum(v["payload"].get("action") == "step_retry" for v in events) == int(enabled)
