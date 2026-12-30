"""工具注册（docs/architecture.md §5.2）。

沿用 mini-claude-code 的装饰器写法，改动三处：参数用 Pydantic 模型定义、JSON Schema 由它生成；
每个工具带风险等级与超时；不再有全局注册表，注册表由组装代码创建并传入。
注册表只登记，不决定可用性 —— 可用工具由会话的 profile 决定（Session.enabled_tools）。
schema 按工具名排序输出，保证请求前缀稳定以命中缓存。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict

from harness.contracts import RiskLevel, ToolContext, ToolResult

type ToolHandler = Callable[[Any, ToolContext], ToolResult]


class NoArgs(BaseModel):
    """没有参数的工具使用的参数模型。Pydantic 不允许直接用 BaseModel 本身。"""

    model_config = ConfigDict(extra="forbid")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args_model: type[BaseModel]
    handler: ToolHandler
    risk: RiskLevel
    timeout_s: float = 30.0
    reconcile: Callable[[Any, ToolContext], ToolResult | None] | None = None

    child_prompt: str | None = None

    def schema(self) -> dict[str, Any]:
        """OpenAI function tool 格式。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


class Registry:
    def __init__(self) -> None:
        self._specs: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if spec.name in self._specs:
            raise ValueError(f"工具重复注册：{spec.name}")
        self._specs[spec.name] = spec

    def tool(
        self,
        *,
        name: str,
        description: str,
        args: type[BaseModel],
        risk: RiskLevel,
        timeout_s: float = 30.0,
    ) -> Callable[[ToolHandler], ToolHandler]:
        """装饰器：把 handler(args, ctx) -> ToolResult 注册为工具。"""

        def decorator(func: ToolHandler) -> ToolHandler:
            self.register(ToolSpec(name, description, args, func, risk, timeout_s))
            return func

        return decorator

    def get(self, name: str) -> ToolSpec | None:
        return self._specs.get(name)

    def names(self) -> list[str]:
        return sorted(self._specs)

    def schemas(self, enabled: Iterable[str]) -> list[dict[str, Any]]:
        """只返回已注册且已启用的工具，按名字排序。"""
        return [self._specs[name].schema() for name in sorted(set(enabled)) if name in self._specs]
