"""检查点。docs/architecture.md §5.4。

三个检查点：调用前（before_tool）、调用后（after_tool）、回答发出前（before_output）。
domain 注册检查函数，harness 只负责按注册顺序调用；具体检查（收益承诺、数字溯源）
在 domain/guards.py。
权限规则回答「能不能调」，检查函数做业务内容检查，两者分开，规则才能保持简单可审计。

检查函数自身出错时一律按拦截处理（宁可拦下，不可放过），由调用方转成错误结果。
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from harness.contracts import ToolCall, ToolResult

if TYPE_CHECKING:
    from harness.session import Session


@dataclass(frozen=True)
class HookOutcome:
    """continue 放行（before_output 可带 replacement 替换回答，如追加风险提示）；
    block 拦下；revise 要求模型按 message 改写回答（每次运行最多一次）。
    放行时也可以带 message 与 details：只标记不拦截的检查（如数字溯源）把结果写进 trace。"""

    action: Literal["continue", "block", "revise"] = "continue"
    message: str = ""
    replacement: str | None = None
    details: dict[str, Any] | None = None


type BeforeTool = Callable[[ToolCall, Session], HookOutcome]
type AfterTool = Callable[[ToolCall, ToolResult, Session], ToolResult]
type BeforeOutput = Callable[[str, Session], HookOutcome]


@dataclass
class HookRegistry:
    before_tool: list[BeforeTool] = field(default_factory=list)
    after_tool: list[AfterTool] = field(default_factory=list)
    before_output: list[BeforeOutput] = field(default_factory=list)

    def run_before_tool(self, call: ToolCall, session: Session) -> HookOutcome:
        """按注册顺序执行，遇到第一个非 continue 的结果即返回。"""
        for hook in self.before_tool:
            outcome = hook(call, session)
            if outcome.action != "continue":
                return outcome
        return HookOutcome()

    def run_after_tool(self, call: ToolCall, result: ToolResult, session: Session) -> ToolResult:
        """依次传递结果，每个检查函数可以返回修改后的结果。"""
        for hook in self.after_tool:
            result = hook(call, result, session)
        return result

    def run_before_output(self, answer: str, session: Session) -> HookOutcome:
        """依次执行；replacement 会传给下一个检查函数，遇到 block / revise 即返回。
        放行的检查函数带的 message 与 details 合并后一起返回。"""
        replacement: str | None = None
        messages: list[str] = []
        details: dict[str, Any] = {}
        for hook in self.before_output:
            outcome = hook(replacement or answer, session)
            details.update(outcome.details or {})
            if outcome.action != "continue":
                return HookOutcome(outcome.action, outcome.message, outcome.replacement,
                                   details or None)  # fmt: skip
            replacement = outcome.replacement or replacement
            messages += [outcome.message] if outcome.message else []
        return HookOutcome(message="；".join(messages), replacement=replacement,
                           details=details or None)  # fmt: skip
