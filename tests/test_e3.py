"""E3 合成归档复核、观测透明性与预算边界。"""

import json
from dataclasses import replace

import pytest

from eval.e3_offline import calibrate, compare, load, main, rows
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


def _write_rows(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")


def _synthetic_archive(tmp_path, samples):
    """仅在临时目录生成合成输入。预先给定期望判分，不能从判分器生成标签。"""
    base, datasets = tmp_path / "archive", tmp_path / "questions"
    base.mkdir(parents=True)
    expected = dict(value=2, unit="percent")
    questions, scores, paths = [], [], []
    for i, (profile, prefix, submit, close) in enumerate(samples, start=1):
        question_id = f"sample{i}"
        questions.append(dict(id=question_id, answer_type="number"))
        submission = dict(status="answered", value=0.02, unit="ratio")
        stop = "completed" if close else "budget_exceeded"
        total = prefix + close
        # 提交前由一次主请求、一次子请求及一次摘要调用产生总用量。
        usage = dict(prompt_tokens=total - 3 - bool(close), completion_tokens=3 + bool(close))
        score = dict(
            session_id="root",
            profile=profile,
            repeat=1,
            question_id=question_id,
            dataset_kind="normal",
            category="valuation_percentile",
            submission=submission,
            expected=expected,
            usage=usage,
            tool_calls=2,
            stop_reason=stop,
            outcome="correct",
            unanswered_reason=None,
        )
        scores.append(score)

        def event(kind, **payload):
            return dict(type=kind, session_id="root", turn=1, payload=payload)

        def tokens(n):
            return dict(prompt_tokens=n - 1, completion_tokens=1)

        events = [
            event("model_response", usage=tokens(submit)),
            event("tool_call_proposed"),
            dict(
                event("model_response", usage=tokens(prefix - submit - 10)),
                session_id="child",
                parent_session_id="root",
            ),
            event("tool_finished", error_code="timeout"),
            event("compaction", summarizer_usage=tokens(10)),
            event("tool_call_proposed"),
            event("tool_finished", error_code="timeout"),
            event("answer_submitted", submission=submission),
        ]
        if close:
            events += [
                event("model_response", usage=tokens(close)),
                event("final_answer", text="2%"),
            ]
        events.append(event("session_end", stop_reason=stop, usage=usage))
        path = base / "raw" / profile / "1" / f"{question_id}.jsonl"
        _write_rows(path, events)
        paths.append(path)
    _write_rows(base / "scores.jsonl", scores)
    _write_rows(base / "config.json", [dict(snapshot_sha256="sample", dataset="questions")])
    _write_rows(datasets / "questions.jsonl", questions)
    gold = dict(snapshot=dict(sha256="sample"), answers={q["id"]: expected for q in questions})
    _write_rows(datasets / "gold_answers.json", [gold])
    return base, datasets, paths


def test_archive_reconciliation(tmp_path):
    # 开发集最近秩 P75 为 1770，进位至 2000。最大正差 100。
    base, data, _ = _synthetic_archive(
        tmp_path / "dev",
        [
            ("constrained", 550, 210, 310),
            ("constrained", 1020, 300, 400),
            ("constrained", 1420, 250, 350),
            ("constrained", 1770, 260, 260),
        ],
    )
    dev = load(base, datasets=data)
    cap, margin = calibrate(dev)
    assert (cap, margin) == (2000, 100)
    assert (dev[0]["prefix"], dev[0]["submit_tokens"], dev[0]["close_tokens"]) == (550, 210, 310)
    base, data, _ = _synthetic_archive(
        tmp_path / "test",
        [
            ("constrained", 1500, 200, 250),
            ("constrained", 1700, 200, 390),
            ("constrained", 1750, 250, 200),
            ("constrained", 1800, 180, 350),
            ("constrained", 2000, 150, 100),
            ("no_offload", 200_001, 100, 0),
            ("no_offload", 1500, 240, 200),
        ],
    )
    test = load(base, datasets=data)
    assert len(test) == 7 and all(r["correct"] for r in test)
    normal = [r for r in test if r["profile"] == "constrained"]
    stats = compare(normal, cap, margin)
    assert (stats["excluded"], stats["eligible"], stats["over"]) == (1, 4, 2)
    assert stats["counts"]["提交轮用量 + 开发集余量"] == {"TP": 1, "TN": 1, "FP": 1, "FN": 1}
    missing, delivered = test[-2:]
    assert missing["prefix"] == 200_001 and missing["timeouts"] == 2
    assert not missing["final"] and not missing["delivered"] and not missing["within"]
    assert missing["post_requests"] == 0
    assert delivered["delivered"] and delivered["within"] and delivered["post_requests"] == 1


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("usage", "inconsistent trace"),
        ("foreign_child", "unrelated session"),
        ("answer", "scoring mismatch"),
        ("label", "scoring mismatch"),
        ("duplicate", "duplicate"),
        ("snapshot", "snapshot mismatch"),
        ("empty", "empty trace"),
    ],
)
def test_archive_rejects_inconsistent_evidence(tmp_path, fault, message):
    base, data, (trace,) = _synthetic_archive(tmp_path, [("constrained", 900, 200, 240)])
    events, scores = rows(trace), rows(base / "scores.jsonl")
    if fault == "usage":
        events[2]["payload"]["usage"]["prompt_tokens"] += 1
    elif fault == "foreign_child":
        events[2]["parent_session_id"] = "unrelated"
    elif fault == "answer":
        scores[0]["submission"]["value"] = 8
        events[7]["payload"]["submission"]["value"] = 8
    elif fault == "label":
        scores[0]["outcome"] = "wrong"
    elif fault == "duplicate":
        scores *= 2
    elif fault == "snapshot":
        _write_rows(base / "config.json", [dict(dataset="questions", snapshot_sha256="other")])
    elif fault == "empty":
        events = []
    _write_rows(base / "scores.jsonl", scores)
    _write_rows(trace, events)
    with pytest.raises(ValueError, match=message):
        load(base, datasets=data)


@pytest.mark.parametrize("missing", ["scores", "trace"])
def test_aggregate_only_is_not_a_replay(tmp_path, capsys, missing):
    base, data, (trace,) = _synthetic_archive(tmp_path, [("constrained", 900, 200, 240)])
    absent = base / "scores.jsonl" if missing == "scores" else trace
    absent.unlink()
    _write_rows(base / "summary.json", [{"count": 1}])
    base.rename(tmp_path / "dev_freeze_e2")
    out = tmp_path / "out"
    argv = ["--reports-dir", str(tmp_path), "--datasets-dir", str(data), "--output", str(out)]
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "仅凭汇总无法复算" in error and absent.name in error
    assert not out.exists()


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


def test_free_sql_exposes_transfer_error(tmp_path):
    base, data, _ = _synthetic_archive(
        tmp_path,
        [
            ("free_sql", 1700, 200, 390),
            ("free_sql", 1700, 200, 390),
            ("constrained", 1700, 200, 390),
        ],
    )
    scores = rows(base / "scores.jsonl")
    scores[1]["dataset_kind"] = "adversarial"
    _write_rows(base / "scores.jsonl", scores)
    other = load(base, free_sql_only=True, datasets=data)
    assert [r["question"] for r in other] == ["sample1"]
    assert compare(other, 2000, 100)["counts"]["提交轮用量 + 开发集余量"] == {"FN": 1}


def test_missing_usage_not_counted_as_free():
    agent, session, _, sink = build([replace(text_reply("ok"), usage=Usage())])
    agent.budget_probe = BudgetProbe()
    assert agent.run(session, "x").succeeded
    assert budgets(sink, "budget_actual")[0]["prompt"] is None
