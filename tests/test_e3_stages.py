"""分阶段估算的门槛、工具变换、记账与实验隔离。"""

import json
from dataclasses import asdict, replace

import pytest

from eval.e3 import comparison_schedule, policy, run, task_key
from eval.tools_eval import register_eval_tools
from harness.budget_probe import BudgetProbe
from harness.budget_stages import Inputs, StagedControl, StagedPolicy, project, schema_chars
from harness.context import TOKENS_PER_CHAR, estimate_tokens
from harness.contracts import ToolCall, ToolResult, Usage
from harness.session import Budget
from scripts.e3_repeat import repeat_plan
from scripts.e3_stage_replay import replay_requests
from tests.fakes import ScriptedModel, call_reply, text_reply
from tests.test_loop import build


def test_comparison_is_paired_and_dev_only():
    plan = comparison_schedule()
    assert len({task_key(t) for t in plan}) == len(plan) == 20
    assert {t["question"] for t in plan} == {"e3d03", "e3d05", "e3d06"}
    for a, b in zip(plan[::2], plan[1::2], strict=True):
        assert dict(a, version=b["version"]) == b
        assert a["version"] != b["version"]
        assert a["fault"] == (a["question"] == "e3d03")
        assert task_key(a).startswith(a["version"] + "_")
    with pytest.raises(ValueError):
        policy("A", "v2")


def test_supplement_reverses_every_pair_and_shares_cost_limit(tmp_path):
    plan = comparison_schedule()
    cfg = dict(plan=plan, max_cny=1)
    (tmp_path / "e3_frozen.json").write_text(json.dumps(cfg), encoding="utf-8")
    rows = [
        dict(key=task_key(t), cost=0.025, currency="CNY", stop_reason="completed") for t in plan
    ]
    scores = tmp_path / "scores.jsonl"
    scores.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    new = repeat_plan(tmp_path, cfg)
    assert new["max_cny"] == pytest.approx(0.5)
    assert len(new["plan"]) == 8
    assert new["plan"] == [dict(t, repeat=2) for t in reversed(plan) if t["cap"] == 28000]
    rows[0]["cost"] = 1
    scores.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="exhausted"):
        repeat_plan(tmp_path, cfg)


def make_controller(arm="C"):
    agent, s, _, sink = build([])
    tools = [
        {"function": {"name": "submit_answer"}},
        {"function": {"name": "ping", "description": "x" * 7000}},
    ]
    ctl = StagedControl(policy=policy(arm, "v2"), events=sink, tools=tools)
    s.append_user("hi")
    s.turn = 2
    return agent, s, sink, ctl


def test_observed_schema_difference_debited_once_then_reset():
    _, s, _, ctl = make_controller()
    prefix = ctl.full + 80
    ctl.record_prefix(ctl.tools)
    s.context_baseline = (4800, 1)
    p = ctl.inputs(s, prefix)
    assert p.explore == 4800
    assert p.submit == 4800 - int(0.35 * (ctl.full - ctl.only_submit))
    assert p.reply == 4800 - int(0.35 * ctl.full)
    # 仅提交后切到无工具，只能扣掉本次实际使用的 submit schema。
    ctl.record_prefix(ctl.tools[:1])
    s.context_baseline = (2230, 1)
    s.append_user("more")
    nxt = ctl.inputs(s, prefix)
    assert nxt.submit == estimate_tokens(s, prefix)
    assert nxt.reply == nxt.submit - int(0.35 * ctl.only_submit)
    ctl.record_prefix([])
    s.context_baseline = (2010, 2)
    assert ctl.inputs(s, prefix).reply == 2010
    s.context_baseline = None
    assert ctl.inputs(s, prefix).reply == estimate_tokens(s, 80)


def test_development_boundary_reopens_exploration_but_never_free():
    cfg = policy("C", "v2")
    for size, left in [(4922, 16996), (5201, 17065)]:
        assert left < size * 3 + cfg.output * 3 + cfg.close
        p = Inputs(size, size - int(7166 * cfg.schema_rate), size - int(8023 * cfg.schema_rate))
        plan = project(cfg, p, need_submit=True, retry=False)
        assert plan.threshold < left
        assert plan.threshold == sum([plan.explore_cost, plan.submit_cost, plan.reply_cost])
        assert plan.threshold - plan.planned == size + cfg.output + 2 * cfg.tool_growth
        assert plan.planned > plan.minimum > p.submit + p.reply
        assert not project(cfg, p, need_submit=False, retry=False).submit_cost


@pytest.mark.parametrize("delta,limited", [(-1, True), (0, False)])
def test_exact_retry_gate(delta, limited):
    def check(cap):
        agent, s, sink, ctl = make_controller("D")
        s.budget.max_session_tokens = cap
        call = ToolCall("id", "run_python", '{"code":"a"}')
        ctl.observe(call, ToolResult.failure("timeout", "timeout", retryable=False))
        assert ctl.prepare(s, ctl.full + 4000, agent.dispatcher)
        assert ctl.refusal(s, call)
        assert not ctl.retry
        retry = next(e.payload for e in sink.events if e.payload.get("action") == "review_retry")
        assert retry["retry_extra"] == ctl.policy.retry_extra
        return retry

    threshold = check(21000)["threshold"]
    assert 10000 < threshold < 21000
    assert check(threshold + delta)["fits"] is not limited


def test_submitted_directly_from_full_tools_uses_actual_prefix():
    submit = call_reply(("submit_answer", '{"status":"unable"}'))
    agent, s, model, sink = build(
        [replace(submit, usage=Usage(3600, 180)), text_reply("unable")],
        enabled=("ping", "submit_answer"),
    )
    register_eval_tools(agent.registry)
    agent.budget_policy = policy("C", "v2")
    agent.budget_probe = BudgetProbe(closing_tool="submit_answer", closing_margin=265)
    assert agent.run(s, "x").succeeded
    assert len(model.requests[0]["tools"]) == 2 and not model.requests[-1]["tools"]
    fc = [e.payload for e in sink.events if e.type == "budget_forecast"][-1]
    assert fc["kind"] == "closing" and fc["method"] == "input_plus_reserve"
    assert (
        fc["prompt"] == [e.payload["prompt"] for e in sink.events if e.type == "budget_action"][-1]
    )
    msgs = model.requests[1]["messages"][len(model.requests[0]["messages"]) :]
    from harness.context import message_chars

    assert fc["prompt"] == 3600 + int(message_chars(msgs) * TOKENS_PER_CHAR) - int(
        schema_chars(model.requests[0]["tools"]) * 0.35
    )


def test_final_only_uses_submit_then_no_tools_and_does_not_unlock():
    agent, s, model, sink = build(
        [call_reply(("submit_answer", '{"status":"unable"}')), text_reply("unable")],
        enabled=("ping", "submit_answer"),
        budget=Budget(max_turns=2),
    )
    register_eval_tools(agent.registry)
    agent.budget_policy = policy("D", "v2")
    assert agent.run(s, "x").succeeded
    assert [len(m["tools"]) for m in model.requests] == [1, 0]
    assert [e.payload["stage"] for e in sink.events if e.type == "budget_action"] == [
        "submit",
        "reply",
    ]


def test_parent_reserve_and_insufficient_budget_stop_before_request():
    agent, s, model, _ = build([], budget=Budget(parent=Budget(max_session_tokens=9001)))
    s.parent_id = "p"
    agent.budget_policy = policy("C", "v2")
    assert agent.run(s, "x").stop_reason == "budget_exceeded"
    assert not model.requests


def test_versioned_resume_with_real_dispatcher(tmp_path):
    plan = comparison_schedule()[:4]
    answers = [
        replace(r, model="deepseek-flash")
        for r in [
            call_reply(("submit_answer", '{"status":"answered","value":12,"unit":"%"}')),
            text_reply("12%"),
        ]
        * 4
    ]
    q = dict(
        question="x",
        category="test",
        answer_type="number",
        expected=dict(status="answered", value=12, unit="percent", answer_type="number"),
    )
    model = ScriptedModel(answers)
    cfg = dict(plan=plan, max_cny=1)
    rows = run(tmp_path, cfg, {"e3d05": q}, model)
    assert all(r["precheck"] for r in rows)
    assert run(tmp_path, cfg, {}, model) == rows
    assert len(model.requests) == 8
    with pytest.raises(ValueError, match="freeze"):
        run(tmp_path, dict(cfg, plan=plan[::-1]), {}, model)
    assert isinstance(policy("D", "v2"), StagedPolicy)


def test_replay_reproduces_recorded_prompt_and_rejects_modified_history():
    agent, s, _, sink = build(
        [
            replace(call_reply(("submit_answer", '{"status":"unable"}')), usage=Usage(3000, 150)),
            text_reply("unable"),
        ],
        enabled=("submit_answer", "ping"),
    )
    register_eval_tools(agent.registry)
    agent.budget_policy = policy("C")
    agent.budget_probe = BudgetProbe(closing_tool="submit_answer", closing_margin=265)
    assert agent.run(s, "q").succeeded
    trace = [asdict(e) for e in sink.events]
    tools = agent.registry.schemas(s.enabled_tools)
    prefix = len(agent.system_prompt) + schema_chars(tools)

    def replay(messages):
        ctl = StagedControl(policy=policy("C", "v2"), tools=tools, events=None)
        return replay_requests(trace, messages, ctl, prefix)

    first, second = replay(s.messages)
    assert first["v1"] == first["v2"]
    assert second["stage"] == "reply" and second["v1"] - second["v2"] == int(
        schema_chars(tools) * 0.35
    )
    with pytest.raises(ValueError, match="differs"):
        replay([{"role": "user", "content": "x" * 50}, *s.messages[1:]])
