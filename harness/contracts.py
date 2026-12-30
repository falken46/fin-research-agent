"""harness 各模块之间交换数据的契约类型。

模型接入、主循环、工具流水线、会话、评测都通过这里的类型传递数据，
避免模块互相 import 形成循环依赖。对应 docs/architecture.md §4、§5。

命名为 contracts 而不是 types：在 harness/ 目录里直接运行脚本时，
types.py 会遮蔽标准库的 types 模块。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from harness.events import emit

if TYPE_CHECKING:
    from harness.artifacts import ArtifactStore
    from harness.events import EventSink, EventType
    from harness.session import Session

RiskLevel = Literal["read", "compute", "export", "meta"]
Decision = Literal["allow", "ask", "deny"]
StopReason = Literal[
    "completed",
    "submitted",
    "max_turns",
    "budget_exceeded",
    "model_error",
    "cancelled",
    "awaiting_approval",
    "needs_review",
    "output_blocked",
]
ErrorCode = Literal[
    "invalid_arguments",
    "tool_not_available",
    "permission_denied",
    "approval_rejected",
    "blocked_by_hook",
    "tool_error",
    "timeout",
    "unknown_skill",
    "subagent_incomplete",
]


@dataclass(frozen=True)
class ToolCall:
    """模型提出的一次工具调用。

    arguments 保留模型给出的原始 JSON 字符串：它可能格式错误或不符合 schema，
    解析与校验由 dispatcher 负责，失败要回传给模型，而不是在这里抛异常。
    """

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class Usage:
    """一次模型调用的 token 用量。

    cache_hit_tokens 对应接口字段 prompt_cache_hit_tokens（已用真实响应验证）。
    """

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cache_hit_tokens: int = 0

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            cache_hit_tokens=self.cache_hit_tokens + other.cache_hit_tokens,
        )


@dataclass(frozen=True)
class ModelReply:
    """归一化后的模型回复。循环是否结束看 tool_calls 是否为空，不只看 finish_reason。

    reasoning 是思考模式下的 reasoning_content。请求带工具时它必须随历史完整回传，
    所以不能只写进 trace 就丢掉（核对官方文档确认）。
    """

    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=Usage)
    finish_reason: str = ""
    reasoning: str = ""
    model: str = ""  # 响应里的实际模型名，服务方可能把旧名转到新模型
    system_fingerprint: str = ""
    transport_retries: int = 0
    reasoning_tokens: int | None = None  # 仅记录服务端明确给出的思考用量


@dataclass(frozen=True)
class ToolError:
    code: ErrorCode
    message: str
    retryable: bool = True


@dataclass(frozen=True)
class ToolResult:
    """工具流水线的统一返回。成功与失败都走这个结构，不向主循环抛异常。"""

    ok: bool
    data: dict[str, Any] | None = None
    artifact_id: str | None = None
    summary: dict[str, Any] | None = None
    error: ToolError | None = None

    @classmethod
    def success(
        cls,
        data: dict[str, Any] | None = None,
        *,
        artifact_id: str | None = None,
        summary: dict[str, Any] | None = None,
    ) -> ToolResult:
        return cls(ok=True, data=data, artifact_id=artifact_id, summary=summary)

    @classmethod
    def failure(cls, code: ErrorCode, message: str, *, retryable: bool = True) -> ToolResult:
        return cls(ok=False, error=ToolError(code=code, message=message, retryable=retryable))

    def to_content(self) -> str:
        """序列化为 tool 消息的 content（docs/architecture.md §4.2 的统一格式）。"""
        payload: dict[str, Any] = {"ok": self.ok}
        if self.error is not None:
            payload["error"] = {
                "code": self.error.code,
                "message": self.error.message,
                "retryable": self.error.retryable,
            }
        if self.data is not None:
            payload["data"] = self.data
        if self.artifact_id is not None:
            payload["artifact_id"] = self.artifact_id
        if self.summary is not None:
            payload["summary"] = self.summary
        return json.dumps(payload, ensure_ascii=False, default=str)


@dataclass(frozen=True)
class ToolContext:
    """工具执行时能拿到的上下文。工具不读模块级全局状态，一切经由这里传入。

    工具经 emit 写业务事件（如渲染后的 SQL），事件自动带上发起它的工具调用；
    artifacts 是大结果外置的产物存储，read_artifact 与沙箱经它读取。
    """

    session: Session
    config: dict[str, Any] = field(default_factory=dict)
    events: EventSink | None = None
    artifacts: ArtifactStore | None = None
    call: ToolCall | None = None
    operation_id: str | None = None  # 仅由可信调度器传入，模型不能指定。

    def emit(self, type: EventType, **payload: Any) -> None:
        """带上 tool_call_id 与工具名：审计据此把 SQL、导出记录与具体哪次调用对上。"""
        if self.call is not None:
            payload = {"tool_call_id": self.call.id, "tool": self.call.name, **payload}
        emit(self.events, self.session, type, **payload)


@dataclass(frozen=True)
class RunResult:
    """一次 run 的结果。只有 completed 算成功，其余停止原因都不当作回答。"""

    session_id: str
    stop_reason: StopReason
    answer: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.stop_reason == "completed"
