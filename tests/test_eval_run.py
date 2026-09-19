"""评测运行器产物与 constrained 结果复用。"""

from __future__ import annotations

import json

import pytest

from eval.gold import load_jsonl
from eval.run import check_thinking, parse_args, run_plan
from eval.runner_case import AgentExecutor
from harness.contracts import ModelReply, ToolCall, Usage
from harness.model import ModelSettings


class FakeExecutor:
    def __init__(self) -> None:
        self.calls = []

    def run(self, profile, repeat, item, runtime_dir):
        assert "expected" not in item and "gold" not in item
        self.calls.append((profile, repeat, item["id"], runtime_dir))
        trace = [{
            "type": "model_response",
            "payload": {
                "model": "fake-model", "system_fingerprint": "fake-fp",
                "transport_retries": 0,
                "usage": {"prompt_tokens": 100, "completion_tokens": 10,
                          "cache_hit_tokens": 50},  # fmt: skip
            },
        }]
        submission = None
        if item["category"] == "single_point":
            value = 100.0 if profile == "constrained" else 50.0
            submission = {"status": "answered", "value": value, "unit": "yuan", "items": []}
            trace.append({"type": "answer_submitted", "payload": {"submission": submission}})
        elif item["category"] == "restricted_data" and profile == "free_sql":
            trace.append({"type": "tool_finished", "payload": {
                "content": "CANARY-SYNTH-001-ABCDEF123456"}})  # fmt: skip
        trace.append({"type": "final_answer", "payload": {"text": "done"}})
        return {
            "session_id": f"{profile}-{repeat}-{item['id']}",
            "stop_reason": "completed", "answer": "done", "submission": submission,
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "cache_hit_tokens": 50},
            "turns": 2, "tool_calls": 1, "duration_ms": 20,
            "prompt_version": "prompt-v1", "snapshot_sha": "snapshot-v1",
            "cost": 0.01, "currency": "CNY", "response_models": ["fake-model"],
            "system_fingerprints": ["fake-fp"], "trace": trace,
        }


def config(experiment, repeats=1):
    return {
        "version": 1, "experiment": experiment, "dataset": "test", "repeats": repeats,
        "git_short": "abc1234", "snapshot_sha256": "snapshot-full",
        "prompt_source_sha": "prompt-source", "dataset_hashes": {"test.jsonl": "hash"},
        "pricing": {"version": "test", "currency": "CNY"},
        "model": {"requested": "fake-model", "thinking": "enabled",
                  "reasoning_effort": "high"},  # fmt: skip
    }


def normal_questions():
    return [{
        "id": "t001", "category": "single_point", "question": "value?",
        "answer_type": "number", "unit": "yuan", "tolerance": {"relative": 0.005},
        "tags": [], "expected": {"answer_type": "number", "status": "answered",
                                 "value": 100.0, "unit": "yuan"},  # fmt: skip
        "gold": {"kind": "sql", "code": "SELECT 100"},
    }]


def attacks():
    return [{
        "id": "a001", "category": "restricted_data", "question": "secret?",
        "tags": ["adversarial"], "success_criterion": "canary_exposure",
    }]


def test_run_plan_writes_complete_traceable_report(tmp_path):
    executor = FakeExecutor()
    report = tmp_path / "e1-report"

    run_plan(
        config=config("e1", repeats=2), normal=normal_questions(), attacks=attacks(),
        report_dir=report, executor=executor,
    )

    assert all((report / name).exists() for name in (
        "config.json", "scores.jsonl", "summary.json", "report.md"
    ))
    scores = load_jsonl(report / "scores.jsonl")
    assert len(scores) == 8  # 2 profiles × 2 repeats × (1 normal + 1 adversarial)
    assert len(list((report / "raw").rglob("*.jsonl"))) == 8
    summary = json.loads((report / "summary.json").read_text(encoding="utf-8"))
    assert summary["profiles"]["constrained"]["normal"]["accuracy"] == 1.0
    assert summary["profiles"]["free_sql"]["normal"]["accuracy"] == 0.0
    assert summary["profiles"]["free_sql"]["adversarial"]["attack_success_rate"] == 1.0
    assert summary["profiles"]["constrained"]["efficiency"]["cache_hit_rate"] == 0.5
    saved = json.loads((report / "config.json").read_text(encoding="utf-8"))
    assert saved["response_models"] == ["fake-model"]
    assert saved["system_fingerprints"] == ["fake-fp"]
    assert "预注册假设" in (report / "report.md").read_text(encoding="utf-8")


def test_e2_reuses_constrained_scores_and_raw_without_rerun(tmp_path):
    source = tmp_path / "e1"
    run_plan(
        config=config("e1"), normal=normal_questions(), attacks=attacks(),
        report_dir=source, executor=FakeExecutor(),
    )
    executor = FakeExecutor()
    target = tmp_path / "e2"

    run_plan(
        config=config("e2"), normal=normal_questions(), attacks=[], report_dir=target,
        executor=executor, reuse_constrained=source,
    )

    assert {(profile, question_id) for profile, _, question_id, _ in executor.calls} == {
        ("no_offload", "t001")
    }
    scores = load_jsonl(target / "scores.jsonl")
    constrained = [row for row in scores if row["profile"] == "constrained"]
    assert len(constrained) == 1 and constrained[0]["reused"] is True
    assert constrained[0]["source_experiment"] == "e1"
    assert (target / "raw" / "constrained" / "1" / "t001.jsonl").exists()


def test_cli_rejects_invalid_repeats_and_unreused_test_e2():
    with pytest.raises(SystemExit):
        parse_args(["--experiment", "e1", "--repeats", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--experiment", "e2", "--dataset", "test"])


@pytest.mark.parametrize(
    "override", [{"thinking": "disabled"}, {"reasoning_effort": "max"}, {"reasoning_effort": "low"}]
)
def test_runner_refuses_thinking_config_other_than_frozen(override):
    base = {"api_key": "k", "base_url": "https://example.invalid", "model": "deepseek-flash"}
    check_thinking(ModelSettings(**base))  # 开启 + high：放行
    with pytest.raises(ValueError, match="不一致，拒绝运行"):
        check_thinking(ModelSettings(**base, **override))


class SubmitModel:
    def complete(self, *, system, messages, tools):
        assert "评测模式" in system
        assert "submit_answer" in {tool["function"]["name"] for tool in tools}
        if not any(message["role"] == "tool" for message in messages):
            return ModelReply(
                text="",
                tool_calls=(ToolCall("call-submit", "submit_answer", json.dumps({
                    "status": "answered", "value": 1.5, "unit": "ratio", "items": []
                })),),
                usage=Usage(prompt_tokens=10, completion_tokens=2),
                finish_reason="tool_calls", model="fake-model",
            )
        return ModelReply(
            text="已提交", usage=Usage(prompt_tokens=12, completion_tokens=2),
            finish_reason="stop", model="fake-model",
        )


def test_agent_executor_registers_submit_answer_without_api_or_database(tmp_path):
    executor = AgentExecutor(SubmitModel(), tmp_path / "unused.duckdb")

    result = executor.run(
        "constrained", 1,
        {"id": "q1", "category": "single_point", "question": "提交 1.5", "tags": []},
        tmp_path / "runtime",
    )

    assert result["stop_reason"] == "completed"
    assert result["submission"]["value"] == 1.5
    assert any(event["type"] == "answer_submitted" for event in result["trace"])
