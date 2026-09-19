"""Skill 目录与按需加载。原 mini-claude-code 的 Skill 测试迁移到新格式。"""

import json
import shutil
from pathlib import Path

import pytest

from harness.contracts import ToolCall
from harness.dispatcher import Dispatcher
from harness.session import Session
from harness.skills import SkillLoader, register_skill_tools, system_prompt_with_skills
from harness.tools import Registry
from tests.fakes import ListSink

ROOT = Path(__file__).resolve().parent.parent
DOMAIN_SKILLS = ROOT / "domain" / "skills"
TMP = Path(__file__).resolve().parent / "_tmp_skills"


@pytest.fixture
def skill_dir():
    shutil.rmtree(TMP, ignore_errors=True)
    TMP.mkdir(parents=True)
    yield TMP
    shutil.rmtree(TMP, ignore_errors=True)


def test_parses_frontmatter_including_windows_line_endings(skill_dir):
    (skill_dir / "b.md").write_bytes("---\r\nname: beta\r\ndescription: B\r\n---\r\n正文".encode())
    (skill_dir / "a.md").write_text("---\nname: alpha\ndescription: A\n---\n\n# A", "utf-8")

    loader = SkillLoader(skill_dir)

    assert loader.get_descriptions() == "- alpha: A\n- beta: B"  # 按名字排序
    assert loader.load_skill("beta").data == {"skill": "beta", "content": "正文"}


def test_unknown_skill_lists_available(skill_dir):
    (skill_dir / "a.md").write_text("---\nname: alpha\ndescription: A\n---\nx", "utf-8")

    result = SkillLoader(skill_dir).load_skill("nope")

    assert result.error.code == "unknown_skill" and "alpha" in result.error.message


def test_domain_manuals_are_present():
    loader = SkillLoader(DOMAIN_SKILLS)

    assert loader.names() == ["bank_metrics", "financial_metrics", "valuation_percentile"]
    assert "不适用" in loader.load_skill("bank_metrics").data["content"]


def test_load_skill_tool_enumerates_names_and_emits_event():
    registry, sink = Registry(), ListSink()
    register_skill_tools(registry, SkillLoader(DOMAIN_SKILLS))
    session = Session(id="s", profile="t", enabled_tools=frozenset({"load_skill"}))
    dispatcher = Dispatcher(registry=registry, events=sink)

    schema = registry.schemas(["load_skill"])[0]["function"]["parameters"]
    def load(call_id: str, name: str) -> ToolCall:
        return ToolCall(call_id, "load_skill", json.dumps({"name": name}))

    ok = dispatcher.execute(load("c1", "bank_metrics"), session)
    bad = dispatcher.execute(load("c2", "x"), session)

    assert schema["properties"]["name"]["enum"] == loader_names()
    assert ok.ok and "skill_loaded" in sink.types()
    assert bad.error.code == "invalid_arguments" and "financial_metrics" in bad.error.message


def test_system_prompt_lists_directory_not_full_text():
    prompt = system_prompt_with_skills("基础提示", SkillLoader(DOMAIN_SKILLS))

    assert prompt.startswith("基础提示") and "- bank_metrics:" in prompt
    assert "净息差" not in prompt  # 全文只在 load_skill 之后进入历史


def loader_names():
    return SkillLoader(DOMAIN_SKILLS).names()
