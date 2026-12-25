"""E3 的历史复算、观测透明性与预算边界。"""

from dataclasses import replace

import pytest

from eval.e3_offline import REPORTS, calibrate, compare, load
from eval.runner_case import AgentExecutor
from harness.budget_probe import BudgetProbe
from harness.context import ContextManager
from harness.contracts import ToolResult, Usage
from harness.hooks import HookOutcome, HookRegistry
from harness.model import ModelError
from harness.session import Budget
from harness.subagent import register_subagent_tool
from tests.fakes import ScriptedModel, call_reply, text_reply
from tests.test_context import rounds
from tests.test_loop import build


def budgets(sink, kind="budget_forecast"):
    return [e.payload for e in sink.events if e.type == kind]


def test_archive_reconciliation():
    dev = load(REPORTS / "dev_freeze_e2")
    test = load(REPORTS / "test_e2")
    assert (len(dev), len(test)) == (40, 360)
    cap, margin = calibrate([r for r in dev if r["profile"] == "constrained"])
    assert (cap, margin) == (21000, 265)
    normal = [r for r in test if r["profile"] == "constrained"]
    stats = compare(normal, cap, margin)
    assert (stats["excluded"], stats["eligible"], stats["over"]) == (5, 175, 48)
    assert stats["counts"]["提交轮用量 + 开发集余量"] == {"TP": 48, "TN": 127}
    missing = [r for r in test if r["correct"] and not r["final"]]
    assert len(missing) == 8 and all(r["post_requests"] == 0 for r in missing)
    by_id = {(r["question"], r["repeat"]): r for r in missing}
    assert by_id["t032", 1]["prefix"] == 388040
    assert by_id["t037", 2]["timeouts"] == 2
    assert (
        sum(
            r["within"]
            for r in test
            if r["profile"] == "no_offload" and r["category"] == "valuation_percentile"
        )
        == 7
    )


def test_exact_fit_and_depleted_prefix_are_distinct():
    records = [
        dict(prefix=70, submit_tokens=25, used=100),
        dict(prefix=100, submit_tokens=25, used=120),
    ]
    result = compare(records, 100, 5)
    assert result["excluded"] == 1
    assert result["counts"]["提交轮用量 + 开发集余量"] == {"TN": 1}


def test_opt_in_probe_keeps_requests_and_outputs_identical():
    runs = []
    for probe in [None, BudgetProbe()]:
        agent, session, model, sink = build([call_reply(("ping", "{}")), text_reply("ok")])
        agent.budget_probe = probe
        result = agent.run(session, "question")
        runs.append((model.requests, result, session.usage, session.messages, session.budget))
        assert len(budgets(sink)) == (2 if probe else 0)
    assert runs[0] == runs[1]
    assert [r["request_id"] for r in budgets(sink)] == [
        r["request_id"] for r in budgets(sink, "budget_actual")
    ]
    assert budgets(sink)[1]["remaining_tokens"] == 200000 - 110


def test_closing_uses_only_usage_known_before_answer(tmp_path):
    snapshots = []
    for tokens in (10, 1000):
        first = call_reply(("submit_answer", '{"status":"answered","value":1.5,"unit":"ratio"}'))
        model = ScriptedModel([first, replace(text_reply("1.5"), usage=Usage(tokens, 5))])
        executor = AgentExecutor(
            model,
            tmp_path / "unused.duckdb",
            budget_probe=BudgetProbe(closing_tool="submit_answer", closing_margin=265),
        )
        result = executor.run("constrained", 1, {"question": "测试"}, tmp_path / str(tokens))
        assert result["submission"]["value"] == 1.5 and result["answer"] == "1.5"
        forecasts = [e["payload"] for e in result["trace"] if e["type"] == "budget_forecast"]
        assert forecasts[-1]["kind"] == "closing"
        snapshots.append(forecasts[-1]["estimate"])
    assert snapshots == [375, 375]


def test_batch_overrun_is_detected_but_not_blocked():
    agent, session, _, sink = build(
        [call_reply(("ping", "{}"), ("ping", "{}"))], budget=Budget(max_tool_calls=1)
    )
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").stop_reason == "budget_exceeded"
    assert [r["would_block"] for r in budgets(sink, "budget_tool")] == [False, True]
    assert session.budget.used_tool_calls == 2


def test_text_over_cap_still_delivered_in_observation_mode():
    agent, session, _, sink = build([text_reply("ok")], budget=Budget(max_session_tokens=100))
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").succeeded
    assert budgets(sink)[0]["action"] == "shrink"
    assert budgets(sink, "budget_actual")[0]["over_by"] == 10


def test_model_error_has_unknown_usage():
    agent, session, _, sink = build([ModelError("offline")])
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").stop_reason == "model_error"
    assert budgets(sink, "budget_actual")[0]["over_by"] is None


def test_compaction_is_charged_before_next_forecast():
    agent, session, _, sink = build(
        [text_reply("answer")], budget=Budget(context_budget_tokens=500)
    )
    session.append_user("first")
    session.messages.extend(rounds(8))
    agent.context = ContextManager(ScriptedModel([text_reply("summary")]), sink)
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "more").succeeded
    summary, first = budgets(sink)
    assert summary["kind"] == "summary"
    assert first["remaining_tokens"] == summary["remaining_tokens"] - 110
    assert first["prompt"] == budgets(sink, "compaction")[0]["after_tokens"]
    assert session.budget.used_tokens == 220


def test_revision_has_distinct_forecast():
    agent, session, _, sink = build([text_reply("x"), text_reply("clean")])
    agent.hooks = HookRegistry(
        before_output=[
            lambda text, s: HookOutcome("revise", "change") if text == "x" else HookOutcome()
        ]
    )
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").answer == "clean"
    assert [r["kind"] for r in budgets(sink)] == ["agent", "revision"]


def test_child_observes_parent_balance_without_double_charge():
    agent, session, _, sink = build(
        [
            call_reply(("spawn_subagent", '{"task":"child"}')),
            text_reply("result"),
            text_reply("done"),
        ],
        enabled=("spawn_subagent", "ping"),
    )
    register_subagent_tool(agent.registry, agent, "sub")
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").succeeded
    assert [r["remaining_tokens"] for r in budgets(sink)] == [200000, 199890, 199780]
    assert session.budget.used_tokens == 330
    assert budgets(sink)[1]["calls_left"] == 29


def test_timeout_triggers_review_without_retrying_automatically(monkeypatch):
    agent, session, model, sink = build(
        [call_reply(("ping", "{}")), text_reply("done")], budget=Budget(max_session_tokens=7500)
    )
    agent.budget_probe = BudgetProbe()
    monkeypatch.setattr(
        agent.dispatcher,
        "execute",
        lambda *args: ToolResult.failure("timeout", "late", retryable=False),
    )
    assert agent.run(session, "x").succeeded
    assert budgets(sink)[1]["action"] == "review_retry"
    assert len(model.requests) == 2


def test_negative_reserve_rejected():
    with pytest.raises(ValueError):
        BudgetProbe(closing_margin=-1)


def test_free_sql_exposes_transfer_error():
    other = load(REPORTS / "test_e1", free_sql_only=True)
    assert len(other) == 180
    assert compare(other, 23100, 265)["counts"]["提交轮用量 + 开发集余量"]["FN"] == 1


def test_missing_usage_not_counted_as_free():
    agent, session, _, sink = build([replace(text_reply("ok"), usage=Usage())])
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").succeeded
    assert budgets(sink, "budget_actual")[0]["prompt"] is None
