"""Synthetic Fin inputs. No local experiments or credentials are required."""

import json

import pytest

from eval.fin_bundle import export_fin_bundle


def event(seq, kind, sid="main-id", parent=None, **payload):
    return dict(
        type=kind, session_id=sid, parent_session_id=parent, seq=seq, turn=1, payload=payload
    )


def sample():
    f = (
        '{"data":{"rows":[{"code":"600001","report_date":"2023-12-31",'
        '"revenue":123456789012345.67891,"roe_weighted":null,"private":"obscure"}]}}'
    )
    return [
        event(1, "session_start", snapshot_sha="abcdef012345", question="do not export"),
        event(
            2,
            "budget_forecast",
            request_id="real-request",
            remaining_tokens=800,
            prompt=12,
            estimate=36,
        ),
        event(3, "model_response", reasoning="obscure", strategy="hidden"),
        event(4, "budget_actual", request_id="real-request", prompt=15, output=8),
        event(5, "subagent_started", child_session_id="other-id", task="obscure"),
        event(1, "session_start", "other-id", "main-id", snapshot_sha="abcdef012345"),
        event(
            2,
            "tool_finished",
            "other-id",
            "main-id",
            tool="query_financials",
            ok=True,
            content=f,
            tool_call_id="private-call",
        ),
        event(
            3,
            "hook_result",
            "other-id",
            "main-id",
            stage="before_output",
            details={
                "number_trace": dict(
                    checked=2,
                    traced=[{"text": "42.6%", "source": "private-call"}],
                    untraced=[{"text": "66 亿元"}],
                )
            },
        ),
        event(
            6,
            "resume_decision",
            phase="tool_pending",
            action="check_receipt",
            reason="receipt_pending",
            remaining_tokens=777,
            remaining_tools=5,
            result=None,
        ),
        event(
            7,
            "tool_reconciled",
            tool="export_report",
            decision="verified",
            tool_call_id="private-call",
            operation_id="obscure",
        ),
        event(
            8,
            "resume_result",
            phase="completed",
            action="check_receipt",
            reason="receipt_pending",
            remaining_tokens=702,
            remaining_tools=4,
            result="completed",
        ),
        event(9, "final_answer", text="obscure"),
    ]


def test_bundle_is_redacted_and_linked(tmp_path):
    root = tmp_path / "bundle"
    export_fin_bundle(sample(), root)
    files = {f.name: f.read_text("utf8") for f in root.iterdir()}
    for private in (
        "do not export",
        "obscure",
        "main-id",
        "other-id",
        "private-call",
        "600001",
        "real-request",
        "hidden",
        "operation_id",
        "reasoning",
    ):
        assert private not in "".join(files.values())
    assert set(files) == {
        "task.json",
        "answer.md",
        "trace.jsonl",
        "manifest.json",
        "budget.json",
        "checkpoints.jsonl",
        "evidence.json",
    }
    trace = [json.loads(s) for s in files["trace.jsonl"].splitlines()]
    assert [x["index"] for x in trace] == list(range(1, 13))
    assert trace[4]["child_id"] == trace[5]["session_id"]
    assert trace[5]["parent_session_id"] == trace[4]["session_id"]
    assert trace[9]["decision"] == "verified"
    rows = json.loads(files["evidence.json"])
    f = rows["financials"][0]["rows"][0]
    assert f["revenue"] == "123456789012345.67891" and f["roe_weighted"] is None
    assert rows["number_checks"][0]["untraced"] == ["66 亿元"]
    q = json.loads(files["budget.json"])[0]
    assert (q["forecast"], q["actual"], q["actual_prompt"], q["output"]) == (2, 4, 15, 8)
    assert len(files["checkpoints.jsonl"].splitlines()) == 2
    assert set(json.loads(files["manifest.json"])["missing"]) == {"question", "answer"}
    with pytest.raises(FileExistsError):
        export_fin_bundle(sample(), root)


@pytest.mark.parametrize(
    "fault",
    [
        "duplicate",
        "reordered",
        "orphan",
        "budget",
        "missing",
        "bad_snapshot",
        "invalid_decimal",
        "bad_secret",
        "broken_number",
        "unpaired",
        "boolseq",
        "overlap",
        "tool_contradiction",
        "reconciled_without_call",
        "changed_budget_delta",
        "missing_parent_key",
    ],
)
def test_bad_inputs_leave_no_partial_output(tmp_path, fault):
    z = sample()
    if fault == "duplicate":
        z[1]["seq"] = 1
    if fault == "reordered":
        z[1], z[2] = z[2], z[1]
    if fault == "orphan":
        z[5]["parent_session_id"] = "stranger"
    if fault == "budget":
        z[3]["payload"]["request_id"] = "leaked-id"
    if fault == "missing":
        del z[2]["payload"]
    if fault == "bad_snapshot":
        z[5]["payload"]["snapshot_sha"] = "1234ffff1234"
    if fault == "invalid_decimal":
        z[6]["payload"]["content"] = z[6]["payload"]["content"].replace(
            "123456789012345.67891", "NaN"
        )
    if fault == "bad_secret":
        z[7]["payload"]["details"]["number_trace"]["untraced"][0]["text"] = "sk-leak"
    if fault == "broken_number":
        z[7]["payload"]["details"]["number_trace"]["checked"] = 4
    if fault == "unpaired":
        z[3]["type"] = "model_response"
    if fault == "overlap":
        z[2] = event(
            3, "budget_forecast", request_id="another", remaining_tokens=50, prompt=2, estimate=3
        )
        z[11] = event(9, "budget_actual", request_id="another", prompt=2, output=1)
    if fault == "tool_contradiction":
        z[6]["payload"]["error_code"] = "tool_error"
    if fault == "reconciled_without_call":
        del z[9]["payload"]["tool_call_id"]
    if fault == "changed_budget_delta":
        z[3]["payload"]["over_by"] = 99
    if fault == "missing_parent_key":
        del z[0]["parent_session_id"]
    if fault == "boolseq":
        z[0]["seq"] = True
    with pytest.raises(ValueError):
        export_fin_bundle(z, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_partial_gaps_are_explicit(tmp_path):
    z = sample()
    del z[5]["payload"]["snapshot_sha"]
    z[3]["payload"].update(prompt=None, output=None)
    z.append(event(10, "hook_result", stage="before_output"))
    m = export_fin_bundle(z, tmp_path / "partial")
    assert m["snapshot"] is None
    assert set(m["missing"]) == {"question", "answer", "budget", "snapshot", "number_checks"}


def test_not_available_is_explicit_not_zero(tmp_path):
    x = [
        event(1, "session_start"),
        event(2, "hook_result", stage="before_output"),
        event(3, "tool_finished", tool="query_financials", ok=True, content='{"data":{}}'),
    ]
    root = tmp_path / "missing"
    export_fin_bundle(x, root, reviewed_question="合成任务", reviewed_answer="合成回复")
    missing = set(json.loads((root / "manifest.json").read_text("utf8"))["missing"])
    assert missing == {"snapshot", "checkpoints", "budget", "financials", "number_checks"}
    assert (root / "answer.md").read_text("utf8") == "合成回复"


@pytest.mark.parametrize(
    "value",
    [
        "C:\\private\\file.env",
        "/home/some/private",
        "Bearer opaque",
        "api_key=hidden",
        "sk-" + "z" * 32,
        "<think>secret</think>",
    ],
)
def test_reviewed_fields_still_reject_sensitive_text(tmp_path, value):
    with pytest.raises(ValueError):
        export_fin_bundle(sample(), tmp_path / "bad", reviewed_answer=value)
