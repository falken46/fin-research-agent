"""harness 内置工具的注册入口：分析计划、口径手册、产物分页读取。

迁移状态：原为 mini-claude-code 导入全部工具模块、靠装饰器副作用注册到全局表的包入口；
现改为显式注册到传入的注册表，spawn_subagent 也在这里注册。
"""

from harness.artifacts import register_artifact_tools
from harness.planning import register_planning_tools
from harness.skills import SkillLoader, register_skill_tools
from harness.tools import Registry


def register_builtin_tools(registry: Registry, skills: SkillLoader) -> None:
    register_planning_tools(registry)
    register_skill_tools(registry, skills)
    register_artifact_tools(registry)
