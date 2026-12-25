import json
import sys
from dataclasses import replace

import duckdb
import pytest

from eval import e3
from eval.e3 import DATA, ROOT, policy, run, schedule, sha256_file
from harness.budget_policy import Control
from harness.context import validate_messages
from harness.contracts import ToolCall, ToolResult
from harness.session import Budget
from scripts.e3_report import recheck
from scripts.e3_subtask import supplement
from tests.fakes import ScriptedModel, call_reply, text_reply
from tests.test_loop import build


def test_holdout_is_optional_checked_and_never_returned(tmp_path, monkeypatch):
    repo = tmp_path / "public"
    dev = repo / "eval/datasets/e3"
    cfg = repo / "eval/reports/test_e2"
    dev.mkdir(parents=True)
    cfg.mkdir(parents=True)
    snapshot = tmp_path / "clean.duckdb"
    duckdb.connect(str(snapshot)).close()
    digest = sha256_file(snapshot)
    hashes = dict(snapshot_sha256=digest, eval_database_sha256=digest)
    (cfg / "config.json").write_text(json.dumps(hashes), encoding="utf-8")
    monkeypatch.setattr(e3, "ROOT", repo)
    monkeypatch.setattr(e3, "DATA", dev)
    monkeypatch.setattr(e3, "SNAPSHOT_PATH", snapshot)
    monkeypatch.setattr(e3, "EVAL_DB_PATH", snapshot)
    for split in ("test", "dev"):
        (dev.parent / f"{split}.jsonl").write_text("", encoding="utf-8")

    def question(i):
        return dict(
            id=f"e3{'d' if i < 10 else 't'}{i}",
            question=f"q{i}",
            codes=[str(i)],
            answer_type="number",
            unit="percent",
            gold={"code": f"select {i}"},
        )

    def write(path, rows):
        path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    write(dev / "dev.jsonl", [question(i) for i in range(10)])
    # Even a stale, malformed file next to the dev set must be ignored.
    (dev / "test.jsonl").write_text("stale", encoding="utf-8")
    normal = e3.prepare()
    assert len(normal) == 10 and normal["e3d1"]["expected"]["value"] == 1
    assert dev / "test.jsonl" not in e3.frozen_files()
    holdout = tmp_path / "extra.jsonl"
    rows = [question(i) for i in range(10, 30)]
    write(holdout, rows)
    assert e3.prepare(check_holdout=holdout) == normal
    for bad, reason in [
        (rows[:-1], "size"),
        ([dict(rows[0], codes=["1"]), *rows[1:]], "duplicate"),
        ([dict(rows[0], gold={"code": "select 1"}), *rows[1:]], "reused gold"),
        ([dict(rows[0], gold={"code": "select null"}), *rows[1:]], "e3t10"),
    ]:
        write(holdout, bad)
        with pytest.raises(ValueError, match=reason):
            e3.prepare(check_holdout=holdout)


def test_holdout_cannot_be_passed_to_live_run(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval.e3", "--live", "--check-holdout", "extra.jsonl"])
    with pytest.raises(SystemExit) as exc:
        e3.main()
    assert exc.value.code == 2


def test_four_arms_freeze_and_resume(tmp_path):
    plan = [schedule()[i] for i in range(4)]
    dev = DATA / "dev.jsonl"
    hashes = {dev.relative_to(ROOT).as_posix(): sha256_file(dev)}
    cfg = {"plan": plan, "max_cny": 1, "hashes": hashes}
    gold = dict(status="answered", value=1.5, unit="percent", answer_type="number")
    q = {
        "e3d01": dict(
            id="e3d01",
            category="short",
            question="x",
            answer_type="number",
            unit="percent",
            expected=gold,
        )
    }
    sub = json.dumps(dict(status="answered", value=1.5, unit="percent"))
    replies = [
        replace(r, model="deepseek-flash")
        for r in [call_reply(("submit_answer", sub)), text_reply("1.5%")] * 4
    ]
    model = ScriptedModel(replies)
    scores = run(tmp_path, cfg, q, model)
    assert len(scores) == 4 and all(r["precheck"] for r in scores)
    assert all("<budget>" not in str(r) for r in model.requests[:2])
    assert all("<budget>" in str(r) for r in model.requests[2:])
    assert model.requests[3]["tools"] and not model.requests[5]["tools"]
    assert run(tmp_path, cfg, q, model) == scores
    assert len(model.requests) == 8
    with pytest.raises(ValueError, match="freeze"):
        run(tmp_path, dict(cfg, max_cny=2), q, model)
    assert all(r["precheck"] for r in recheck(tmp_path, q))
    assert supplement(tmp_path, cfg)["max_cny"] == 1 - sum(r["cost"] for r in scores)
    # Older development runs also fingerprinted an unused split.
    archive = tmp_path / "e3_frozen.json"
    hashes["eval/datasets/e3/test.jsonl"] = "unused"
    archive.write_text(json.dumps(cfg), encoding="utf-8")
    assert len(recheck(tmp_path, q)) == 4
    archive.write_text(
        json.dumps(dict(cfg, plan=[dict(plan[0], question="e3t01")])), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="development-only"):
        recheck(tmp_path, q)
    archive.write_text(json.dumps(cfg), encoding="utf-8")
    scores[0]["cap"] += 1
    (tmp_path / "scores.jsonl").write_text("\n".join(map(json.dumps, scores)), encoding="utf-8")
    with pytest.raises(ValueError, match="plan"):
        recheck(tmp_path, q)


def test_stop_too_little_budget():
    agent, s, m, _ = build([], budget=Budget(max_session_tokens=80))
    agent.budget_policy = policy("C")
    assert agent.run(s, "x").stop_reason == "budget_exceeded"
    assert not m.requests


def test_timeout_repeat_and_changed_arguments():
    agent, s, _, sink = build([])
    call = ToolCall("id", "run_python", '{"code":"a","inputs":[]}')
    for arm in "CD":
        ctl = Control(policy(arm), sink)
        ctl.observe(call, ToolResult.failure("timeout", "x", retryable=False))
        assert ctl.prepare(s, 0, agent.dispatcher)
        assert bool(ctl.refusal(s, replace(call, arguments='{"inputs": [], "code": "a"}'))) == (
            arm == "D"
        )
        assert ctl.refusal(s, replace(call, arguments='{"code":"b"}')) is None
    assert sink.types().count("budget_action") == 3


def test_batch_keeps_call_pairs():
    agent, s, model, sink = build(
        [call_reply(("ping", "{}"), ("ping", "{}")), text_reply("ok")],
        budget=Budget(max_tool_calls=2),
    )
    agent.budget_policy = policy("C")
    agent.run(s, "x")
    assert s.budget.used_tool_calls == 1
    assert not validate_messages(model.requests[1]["messages"])
    assert any(e.payload.get("action") == "block_tool" for e in sink.events)


def test_smaller_view_keeps_artifact_reference():
    agent, s, _, sink = build([])
    s.append_user("x")
    s.append_assistant(call_reply(("ping", "{}")))
    s.append_tool(
        "call_0",
        ToolResult.success(artifact_id="a_12345678", summary={"preview": ["x" * 4096], "rows": 1}),
    )
    assert Control(policy("D"), sink).shrink(s, agent.dispatcher)
    content = s.messages[-1]["content"]
    assert "preview" not in content and "a_12345678" in content
    assert not validate_messages(s.messages)
