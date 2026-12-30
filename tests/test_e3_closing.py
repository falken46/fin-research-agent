import json
from copy import deepcopy
from dataclasses import replace

import pytest

from domain.final_answer import verified_pb
from eval.e3 import policy
from eval.e3_closing import build_view, close, matches_proof, schedule
from eval.tools_eval import register_eval_tools
from harness.artifacts import ArtifactStore
from harness.hooks import HookRegistry
from harness.model import Pricing, Rates
from scripts.e3_closing_report import ledger, paired, summarize
from tests.fakes import call_reply, text_reply
from tests.test_e3_final import ANSWER, FAILURES, PROOF
from tests.test_loop import build


def test_schedule_balances_order():
    plan = schedule()
    assert len(set(t["key"] for t in plan)) == len(plan) == 8
    questions = {t["question"] for t in plan}
    assert len(questions) == 2
    for cap in (21000, 28000):
        for q in questions:
            assert sorted(t["order"] for t in plan if t["question"] == q and t["cap"] == cap) == [
                ["compact", "full"],
                ["full", "compact"],
            ]


def test_prefix_pauses_at_submit_without_consuming_final_reply():
    agent, s, model, sink = build(
        [
            call_reply(("submit_answer", '{"status":"answered","unit":"%","value":43.75}')),
            text_reply("not sent"),
        ],
        enabled=("submit_answer",),
    )
    register_eval_tools(agent.registry)
    agent.budget_policy = policy("C", "batch")
    assert agent.run(s, "question", pause_on_submit=True).stop_reason == "submitted"
    assert len(model.requests) == 1 and s.turn == 1 and "final_answer" not in sink.types()
    assert matches_proof(dict(status="answered", value=43.75, unit="%"), PROOF)
    assert not matches_proof(dict(status="answered", value=43.75, unit="元"), PROOF)
    assert not matches_proof(dict(status="answered", value=49, unit="%"), PROOF)
    assert not matches_proof(dict(status="unable"), PROOF)


def paid(reply):
    return replace(reply, model="deepseek-flash")


def test_shared_history_unchanged_different_views_and_costs(tmp_path):
    fragment = next(c["answer"] for c in FAILURES if c["case"] == "protocol-fragment")
    agent, s, model, _ = build(
        [
            paid(text_reply(fragment)),
            paid(text_reply(ANSWER)),
            paid(text_reply(ANSWER)),
        ]
    )
    agent.hooks = HookRegistry()
    s.append_user("question")
    s.append_user("<budget>history_only</budget>")
    s.budget.charge(tokens=333, tool_calls=2)
    s.turn = 2
    snapshot = deepcopy(s)
    full = close(agent, s, "question", PROOF, "full", tmp_path)
    short = close(agent, s, "question", PROOF, "compact", tmp_path)
    assert s == snapshot
    assert full["stop"] == short["stop"] == "completed"
    assert full["initial_balance"] == short["initial_balance"] == 200000 - 333
    assert full["closing_tokens"] == 220 and short["closing_tokens"] == 110
    assert full["revisions"] == 1 and short["revisions"] == 0
    assert "history_only" in str(model.requests[0]) and "history_only" not in str(
        model.requests[-1]
    )
    assert all(not r["tools"] and PROOF.card() in str(r) for r in model.requests)
    assert len(build_view("compact", s, "question", PROOF)) == 1
    events = [
        json.loads(line)
        for line in (tmp_path / "full" / f"{s.id}.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    rejected = [e["payload"]["text"] for e in events if e["type"] == "closing_rejected"]
    assert rejected == [fragment]
    assert "DSML" not in str(model.requests[1])
    assert [e["payload"]["text"] for e in events if e["type"] == "final_answer"] == [ANSWER]
    rates = Rates(0, 1, 1)
    price = Pricing("unit", "CNY", rates, rates)
    assert ledger(events, price)["tokens"] == full["closing_tokens"]
    receipt = next(e["payload"] for e in events if e["type"] == "budget_actual")
    receipt["prompt"] += 1
    with pytest.raises(ValueError, match="ledger mismatch"):
        ledger(events, price)


def test_denominator_keeps_unsubmitted_attempts():
    rows = [dict(cap=21000, branches={}, prefix={"cost": 0.1})]
    for summary in summarize(rows):
        assert summary["planned"] == 1
        assert summary["forked"] == summary["passed"] == 0
        assert summary["total_cost"] == 0.1 and summary["closing_p95_ms"] is None


def test_paired_delivery_includes_zero_for_failed_prefix():
    missed = dict(cap=21000, question="a", branches={})
    ok = dict(full=dict(passed=False, tokens=100), compact=dict(passed=True, tokens=20))
    a = dict(cap=21000, question="a", branches=ok)
    b = dict(cap=21000, question="b", branches=ok)
    stats = paired([a, missed, b])[0]
    assert stats["pair_changes"] == [2, 1, 0]
    assert stats["delivery_delta"] == 0.75
    assert stats["bootstrap_95"] == [0.5, 1]
    assert stats["pairs_saving_tokens"] == 2 and stats["tokens_saved"] == 160


def test_revision_specifies_verified_counts_and_direction(tmp_path):
    wrong = ANSWER.replace("7/16", "9/16").replace("低于", "高于")
    agent, s, m, _ = build([paid(text_reply(wrong)), paid(text_reply(ANSWER))])
    agent.hooks = HookRegistry()
    s.append_user("q")
    assert close(agent, s, "q", PROOF, "compact", tmp_path)["stop"] == "completed"
    request = m.requests[1]["messages"][-1]["content"]
    assert "7/16" in request and "严格小于" in request and "9/16" not in request


def test_no_more_requests_on_underfunded_or_illegal_tool_branch(tmp_path):
    agent, s, m, _ = build([paid(call_reply(("ping", "{}")))])
    agent.hooks = HookRegistry()
    s.append_user("q")
    assert close(agent, s, "q", PROOF, "full", tmp_path)["stop"] == "output_blocked"
    assert not s.budget.used_tool_calls
    s.budget.max_session_tokens = 111
    result = close(agent, s, "q", PROOF, "compact", tmp_path)
    assert result["stop"] == "budget_exceeded" and result["cost"] == 0
    assert len(m.requests) == 1


def test_no_new_query_and_no_credit_for_disconnected_or_truncated_evidence(tmp_path):
    store = ArtifactStore(tmp_path)
    company = "000000"
    question = (
        "虚构样本甲（000000）2016-01-01 至 2016-12-31 按自然年计算 "
        "PB 的中位数，PB < 当年中位数，按交易日计权。"
    )
    rows = [dict(code=company, trade_date=f"2016-01-0{v}", pb=v) for v in (1, 2, 3)]
    aid = store.save_rows("s", "query_valuation", rows)

    def event(kind, **payload):
        return dict(type=kind, session_id="s", turn=1, payload=payload)

    query = dict(codes=[company], start_date="2016-01-01", end_date="2016-12-31")
    table = dict(
        ok=True,
        artifact_id=aid,
        summary=dict(rows=3),
        data=dict(truncated=False, names={company: "虚构样本甲"}, fields={"pb": {}}),
    )
    events = [
        event("session_start", question=question),
        event(
            "tool_call_proposed",
            tool="query_valuation",
            tool_call_id="a",
            arguments=json.dumps(query),
        ),
        event(
            "tool_finished",
            tool="query_valuation",
            tool_call_id="a",
            ok=True,
            content=json.dumps(table),
        ),
        event(
            "tool_call_proposed",
            tool="run_python",
            tool_call_id="b",
            arguments=json.dumps(dict(inputs=[aid])),
        ),
        event("sandbox_executed", tool_call_id="b", exit_code=0, inputs=[aid]),
        event(
            "tool_finished",
            tool="run_python",
            tool_call_id="b",
            ok=True,
            content=json.dumps(dict(ok=True, data=dict(stdout="1/3"))),
        ),
    ]
    assert verified_pb(question, events, store).hits == 1
    for index in range(1, 6):
        assert verified_pb(question, events[:index] + events[index + 1 :], store) is None
    bad = deepcopy(events)
    bad[4]["session_id"] = "foreign"
    assert not verified_pb(question, bad, store)
    rejected = deepcopy(events)
    rejected[4]["payload"]["rejected"] = True
    assert verified_pb(question, rejected, store) is None
    table["data"]["truncated"] = True
    events[2]["payload"]["content"] = json.dumps(table)
    assert not verified_pb(question, events, store)
