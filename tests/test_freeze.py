"""冻结：指纹覆盖 prompt 源文件与工具定义；test 集只能在冻结版本上跑。"""

from __future__ import annotations

import json

import pytest

from eval import freeze
from eval.tools_eval import register_eval_tools
from harness.tools import ToolSpec

MODEL = {"requested": "deepseek-flash", "thinking": "enabled", "reasoning_effort": "high"}


def test_fingerprint_is_deterministic():
    assert freeze.fingerprint(MODEL) == freeze.fingerprint(MODEL)


def test_changing_eval_instruction_changes_prompt_fingerprint(monkeypatch):
    before = freeze.prompt_source_sha()
    monkeypatch.setattr(freeze, "EVAL_INSTRUCTION", freeze.EVAL_INSTRUCTION + "多一句")
    assert freeze.prompt_source_sha() != before


def test_changing_a_tool_description_changes_tool_fingerprint(monkeypatch):
    before = freeze.tool_schema_sha()

    def register_with_new_wording(registry):
        register_eval_tools(registry)
        spec = registry.get("submit_answer")
        registry._specs["submit_answer"] = ToolSpec(
            spec.name, spec.description + "（改了说明）", spec.args_model, spec.handler, spec.risk
        )

    monkeypatch.setattr(freeze, "register_eval_tools", register_with_new_wording)
    assert freeze.tool_schema_sha() != before


def test_check_frozen_refuses_missing_or_changed_versions(tmp_path):
    path = tmp_path / "frozen.json"
    current = {"prompt_source_sha": "a", "tool_schema_sha": "b", "model": "deepseek-flash",
               "thinking": "enabled", "reasoning_effort": "high"}  # fmt: skip

    with pytest.raises(ValueError, match="尚未冻结"):
        freeze.check_frozen(current, path)
    path.write_text(json.dumps({**current, "tool_schema_sha": "old"}), encoding="utf-8")
    with pytest.raises(ValueError, match="tool_schema_sha"):
        freeze.check_frozen(current, path)
    path.write_text(json.dumps({**current, "model": "other-model"}), encoding="utf-8")
    with pytest.raises(ValueError, match="model"):
        freeze.check_frozen(current, path)  # 换了模型也要拦下
    path.write_text(json.dumps({**current, "frozen_at": "2026-09-19"}), encoding="utf-8")
    assert freeze.check_frozen(current, path)["frozen_at"] == "2026-09-19"
