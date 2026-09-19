"""Skill 目录与按需加载。docs/architecture.md §5.7。

迁移自 mini-claude-code 的 Skill 加载：保留「system prompt 只放目录、全文经 load_skill 按需加载」
的机制与 frontmatter 解析。改动：
- 不再有模块级全局加载器，目录由组装代码传入（harness 不知道 domain 的路径）
- 目录按名字排序，保证 system prompt 前缀稳定；全文作为工具结果进入历史，不改前缀
- load_skill 的参数用枚举列出可用手册，名字写错时校验错误会直接列出可选项
- 原 skill_tool.py 合并进本模块
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, create_model

from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec


class SkillLoader:
    """扫描目录下的 Markdown Skill 文件。"""

    def __init__(self, skills_dir: Path) -> None:
        self.skills_dir = skills_dir
        self.skills: dict[str, dict[str, str]] = {}
        self.reload()

    def reload(self) -> None:
        self.skills.clear()
        if not self.skills_dir.exists():
            return
        for file_path in sorted(self.skills_dir.glob("*.md")):
            meta, body = self._parse_markdown(file_path.read_text(encoding="utf-8"))
            name = meta.get("name", file_path.stem)
            self.skills[name] = {
                "name": name,
                "description": meta.get("description", ""),
                "body": body,
            }

    def _parse_markdown(self, text: str) -> tuple[dict[str, str], str]:
        """解析简单 frontmatter；不引入 YAML 依赖。"""
        text = text.replace("\r\n", "\n")
        if not text.startswith("---\n"):
            return {}, text.strip()
        end = text.find("\n---\n", 4)
        if end == -1:
            return {}, text.strip()
        meta: dict[str, str] = {}
        for line in text[4:end].splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                meta[key.strip()] = value.strip()
        return meta, text[end + len("\n---\n") :].strip()

    def names(self) -> list[str]:
        return sorted(self.skills)

    def get_descriptions(self) -> str:
        """system prompt 里的目录：按名字排序，内容不变则前缀不变。"""
        if not self.skills:
            return "（暂无口径手册）"
        return "\n".join(
            f"- {name}: {self.skills[name]['description'] or '无简介'}" for name in self.names()
        )

    def load_skill(self, name: str) -> ToolResult:
        skill = self.skills.get(name)
        if skill is None:
            available = "、".join(self.names()) or "（无）"
            return ToolResult.failure("unknown_skill", f"没有口径手册 {name}；可用：{available}")
        return ToolResult.success({"skill": name, "content": skill["body"]})


def system_prompt_with_skills(base: str, loader: SkillLoader) -> str:
    heading = "## 可用的口径手册（需要时用 load_skill 加载全文）"
    return f"{base}\n\n{heading}\n{loader.get_descriptions()}"


def register_skill_tools(registry: Registry, loader: SkillLoader) -> None:
    names = loader.names()
    if not names:
        return
    args_model = create_model(
        "LoadSkillArgs",
        name=(Literal[tuple(names)], Field(description="要加载的口径手册名")),
    )

    def load_skill(args, ctx: ToolContext) -> ToolResult:
        result = loader.load_skill(args.name)
        if result.ok:
            ctx.emit("skill_loaded", skill=args.name)
        return result

    registry.register(
        ToolSpec(
            "load_skill",
            "按名称加载口径手册全文。涉及指标口径、估值分位算法或银行业指标时先加载对应手册。",
            args_model,
            load_skill,
            "meta",
            5,
        )
    )
