"""验证未脱敏实验结果与公开报告目录的隔离。"""

import json

import pytest

from eval import e3, e3_closing
from eval.freeze import fingerprint, freeze
from eval.gold import sha256_file
from eval.run import _report_dir, parse_args, run_plan
from eval.run_paths import ROOT, private_output, runs_root
from tests.test_eval_run import FakeExecutor, config, normal_questions


def test_default_and_external_run_paths(tmp_path, monkeypatch):
    monkeypatch.delenv("FIN_EVAL_RUNS_DIR", raising=False)
    for experiment in ("e1", "e2", "e3"):
        assert runs_root(experiment) == ROOT / "runtime" / experiment
    monkeypatch.setenv("FIN_EVAL_RUNS_DIR", str(tmp_path))
    assert runs_root() == tmp_path / "E3"
    args = parse_args(["--experiment", "e1", "--dataset", "dev"])
    assert _report_dir(args, "abc").parent == tmp_path / "E1"
    args.output = tmp_path / "custom"
    assert _report_dir(args, "abc") == args.output
    monkeypatch.setenv("FIN_EVAL_RUNS_DIR", str(ROOT / "eval" / "reports"))
    with pytest.raises(ValueError, match="runtime"):
        runs_root()


def test_raw_outputs_cannot_land_in_public_tree():
    path = ROOT / "runtime" / ".." / "eval" / "reports" / "private"
    for entry in (e3.run, e3_closing.run):
        with pytest.raises(ValueError, match="runtime"):
            entry(path, {}, {}, None)
    with pytest.raises(ValueError, match="runtime"):
        run_plan(config={}, normal=[], attacks=[], report_dir=path, executor=None)
    assert private_output(ROOT / "runtime" / "e3") == ROOT / "runtime" / "e3"


def test_external_reports_preserve_provenance_without_local_paths(tmp_path):
    source, target = tmp_path / "batch1", tmp_path / "batch2"
    executor = FakeExecutor()
    for exp, path, reuse in [("e1", source, None), ("e2", target, source)]:
        run_plan(
            config=config(exp),
            normal=normal_questions(),
            attacks=[],
            report_dir=path,
            executor=executor,
            reuse_constrained=reuse,
        )
    assert all(call[-1].is_relative_to(tmp_path) for call in executor.calls)
    ref = json.loads((target / "config.json").read_text(encoding="utf-8"))[
        "reused_constrained_from"
    ]
    assert ref == "sha256:" + sha256_file(source / "config.json")
    dev = config("e1")
    dev["dataset"] = "dev"
    fp = fingerprint(dev["model"])
    dev.update(prompt_source_sha=fp["prompt_source_sha"], tool_schema_sha=fp["tool_schema_sha"])
    (source / "config.json").write_text(json.dumps(dev), encoding="utf-8")
    result = freeze([source], tmp_path / "frozen.json")
    assert result["dev_reports"] == ["sha256:" + sha256_file(source / "config.json")]
