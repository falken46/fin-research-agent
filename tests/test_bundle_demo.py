"""验证合成财报经过真实导出器后保留的证据和明确缺失项。"""

import hashlib
import json
import sys

import pytest

from scripts.bundle_demo import main


def test_bundle_demo_exports_only_approved_evidence(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["bundle_demo"])
    main()
    root = tmp_path / "runtime/demo/fin-bundle"
    files = {f.name: f.read_bytes() for f in tmp_path.rglob("*") if f.is_file()}
    assert set(files) == {
        "manifest.json",
        "trace.jsonl",
        "task.json",
        "answer.md",
        "evidence.json",
        "budget.json",
        "checkpoints.jsonl",
    }
    assert all(f.parent == root for f in tmp_path.rglob("*") if f.is_file())
    manifest = json.loads(files.pop("manifest.json"))
    assert manifest["version"] == "fin-bundle-v1"
    assert manifest["sha256"] == {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    assert manifest["counts"] == dict(
        events=7, sessions=1, queries=1, rows=2, checks=0, budget_pairs=0, checkpoints=0
    )
    assert manifest["missing"] == [
        "answer",
        "budget",
        "checkpoints",
        "number_checks",
        "question",
        "snapshot",
    ]
    assert manifest["snapshot"] is None
    assert json.loads(files["task.json"]) == {"question": None}
    assert not files["answer.md"] and not files["checkpoints.jsonl"]
    assert json.loads(files["budget.json"]) == []
    evidence = json.loads(files["evidence.json"])
    assert evidence["number_checks"] == []
    [query] = evidence["financials"]
    assert query["rows"] == [
        {"entity": "e1", "report_date": "2017-12-31", "revenue": "800000"},
        {"entity": "e1", "report_date": "2018-12-31", "revenue": "1000000"},
    ]
    trace = [json.loads(line) for line in files["trace.jsonl"].splitlines()]
    event = trace[query["index"] - 1]
    assert event["type"] == "tool_finished" and event["tool"] == "query_financials"
    assert event["session_id"] == "s1" and event["call_id"] == "c1" and event["ok"]
    assert all("payload" not in item for item in trace)
    body = b"".join(files.values()).decode()
    for private in ("990099", "样本甲", "demo-query", "demo-session", "arguments", "80 万元"):
        assert private not in body


def test_custom_output_rejects_repeated_export(tmp_path, monkeypatch):
    folder = tmp_path / "separate"
    monkeypatch.setattr(sys, "argv", ["bundle_demo", "--output", str(folder)])
    main()
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(SystemExit) as err:
        main()
    assert err.value.code == 2
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}
