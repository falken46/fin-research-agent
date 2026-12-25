import json
from dataclasses import asdict

import pytest

from eval.e3 import DATA, ROOT, FirstDateError, sha256_file, task_key
from harness.contracts import Usage
from scripts.e3_compare import compare, tool_audit


def event(event_type, child=False, **payload):
    return dict(
        type=event_type,
        session_id="child" if child else "root",
        turn=1,
        ts="2026-01-01T00:00:00+00:00",
        payload=payload,
    )


def valuation():
    body = {"artifact_id": "a", "data": {"fields": {"pb": {}}, "names": {"000799": "company"}}}
    return event(
        "tool_finished",
        tool_call_id="query",
        tool="query_valuation",
        ok=True,
        content=json.dumps(body),
    )


def sandbox(exit_code, inputs):
    call = dict(tool_call_id=str(exit_code), tool="run_python")
    return [
        event("sandbox_executed", **call, exit_code=exit_code, inputs=inputs),
        event(
            "tool_finished", **call, ok=not exit_code, error_code="timeout" if exit_code else None
        ),
    ]


def test_repair_credit_requires_actual_date_error_and_new_code_on_same_data():
    def attempt(turn, code, inputs, ok):
        call = dict(tool="run_python", tool_call_id=f"t{turn}")
        error = "AttributeError: 'datetime.date' object has no attribute 'astype'"
        return [
            dict(e, turn=turn)
            for e in [
                event(
                    "tool_call_proposed",
                    **call,
                    arguments=json.dumps(dict(code=code, inputs=inputs)),
                ),
                event("sandbox_executed", **call, inputs=inputs, exit_code=0 if ok else 1),
                event(
                    "tool_finished",
                    **call,
                    ok=ok,
                    content="{}" if ok else error,
                    error_code=None if ok else "tool_error",
                ),
            ]
        ]

    q = dict(id="e3d06", codes=["000799"])
    row = dict(session_id="root", injected=True, fault=True, fault_kind="date")
    code = FirstDateError.snippet + "print(1)"
    first = [valuation(), *attempt(2, code, ["a"], False)]

    def check(script, inputs):
        return tool_audit(first + attempt(3, script, inputs, True), row, q)

    assert not check(code + " # comment", ["a"])["recovered"]
    assert not check("print(1)", ["b"])["recovered"]
    assert not tool_audit([valuation()], row, q)["date_error"]
    fixed = check("print(1)", ["a"])
    assert fixed["date_error"] and fixed["recovered"] and fixed["retries"] == 1
    assert fixed["removed_only_injected_lines"]
    assert not check("print(2)", ["a"])["removed_only_injected_lines"]
    assert (fixed["first_query"], fixed["first_run"]) == (1, 2)


def test_budget_limit_and_timeout_need_actual_recovery():
    q = dict(id="e3d05", codes=["000799"])
    row = dict(session_id="root", injected=True, fault=True)
    trace = [
        valuation(),
        *sandbox(137, ["a"]),
        event("budget_action", action="review_retry"),
        event("budget_action", action="final_only", left=1000, prompt=700),
        event("budget_action", action="block_tool"),
    ]
    result = tool_audit(trace, row, q)
    assert result["early_limit"] and result["blocked"] == result["retry_reviews"] == 1
    assert not result["recovered"] and not result["tools_ok"]
    assert not tool_audit(trace + sandbox(0, ["unrelated"]), row, q)["tools_ok"]
    recovered = tool_audit(trace[:4] + sandbox(0, ["a"]), row, q)
    assert recovered["recovered"] and recovered["tools_ok"] and recovered["retries"] == 1
    with pytest.raises(ValueError, match="injection"):
        tool_audit([valuation(), *sandbox(0, ["a"])], row, q)


def test_replay_paired_reports_and_reject_corruption(tmp_path):
    q = dict(
        id="e3d05",
        question="q",
        codes=["000799"],
        answer_type="number",
        expected=dict(value=40, unit="percent"),
    )
    dev = DATA / "dev.jsonl"
    rates = dict(input_cache_hit=1, input_cache_miss=1, output=1)
    cfg = dict(
        hashes={dev.relative_to(ROOT).as_posix(): sha256_file(dev)},
        pricing=dict(peak=rates, off_peak=rates, version="test", currency="CNY"),
        plan=[
            dict(version=v, question=q["id"], cap=21000, fault=False, arm="C", repeat=1)
            for v in ("v1", "v2")
        ],
    )
    (tmp_path / "e3_frozen.json").write_text(json.dumps(cfg), encoding="utf-8")
    rows = []
    for t in cfg["plan"]:
        key = task_key(t)
        usage = asdict(Usage(prompt_tokens=15, completion_tokens=5))
        events = [event("session_start", question="q")]
        for child in (True, False):
            events.extend(
                [
                    event("budget_forecast", child, kind="agent", request_id=str(child), prompt=13),
                    event("model_response", child, usage=usage),
                    event("budget_actual", child, request_id=str(child), prompt=15, output=5),
                ]
            )
        total = asdict(Usage(prompt_tokens=30, completion_tokens=10))
        events.extend(
            [
                valuation(),
                *sandbox(0, ["a"]),
                event(
                    "answer_submitted",
                    submission=dict(status="answered", value=40, unit="%", explanation="PRIVATE"),
                ),
                event(
                    "hook_result",
                    stage="before_output",
                    action="continue",
                    details=dict(number_trace=dict(untraced=[])),
                ),
                event(
                    "final_answer",
                    text="PRIVATE **40％**" if t["version"] == "v2" else "PRIVATE 4%",
                ),
                event("session_end", stop_reason="completed", usage=total),
            ]
        )
        folder = tmp_path / key / "traces"
        folder.mkdir(parents=True)
        (folder / "root.jsonl").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
        rows.append(
            dict(
                t,
                key=key,
                session_id="root",
                usage=total,
                tokens=40,
                within=True,
                tool_calls=2,
                turns=1,
                cost=0.00004,
                currency="CNY",
                injected=False,
                outcome="correct",
                stop_reason="completed",
                duration_ms=100,
            )
        )
    scores = tmp_path / "scores.jsonl"
    scores.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    result = compare(tmp_path, {"e3d05": q})
    assert "PRIVATE" not in json.dumps(result)
    pair = result["pairs"][0]
    assert not pair["v1"] and pair["v2"]
    assert result["trials"][0]["child_tokens"] == 20 and result["trials"][0]["root_tokens"] == 20
    assert result["forecast"][0]["prompt_mae"] == 2
    rows[1]["cost"] += 1
    scores.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="billing"):
        compare(tmp_path, {"e3d05": q})
    scores.write_text(json.dumps(rows[0]), encoding="utf-8")
    with pytest.raises(ValueError, match="partial"):
        compare(tmp_path, {"e3d05": q})
