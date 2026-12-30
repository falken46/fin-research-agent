"""主循环在一次成功提交时的执行位置。只描述下一步，不自动重放请求。"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, model_validator

from harness.contracts import Usage
from harness.family_state import Family


class ChildLink(BaseModel):
    """父会话在等待子结果期间持有，子会话每次落盘时共同更新。"""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    child_id: str
    child_digest: str
    binding: str = ""
    tokens_before: NonNegativeInt
    tools_before: NonNegativeInt
    usage_before: Usage
    unresolved: tuple[str, ...] = ()


type Phase = Literal[
    "untracked",
    "ready",
    "summary_pending",
    "summary_done",
    "model_pending",
    "tools_pending",
    "tool_pending",
    "waiting_approval",
    "tools_done",
    "output_check",
    "revising",
    "output_ready",
    "completed",
    "stopped",
]

# pending 可能处在请求刚发出或结果尚未提交的窗口，不能据此断定对方没有执行。
NEXT_ACTION: dict[Phase, str] = {
    "untracked": "review",
    "ready": "prepare_turn",
    "summary_pending": "review",
    "summary_done": "prepare_request",
    "model_pending": "review",
    "tools_pending": "dispatch_tool",
    "tool_pending": "review",
    "waiting_approval": "await_approval",
    "tools_done": "finish_round",
    "output_check": "check_output",
    "revising": "prepare_revision",
    "output_ready": "finish_output",
    "completed": "done",
    "stopped": "stop",
}
QUEUE_PHASES = frozenset({"tools_pending", "tool_pending", "waiting_approval", "tools_done"})

# 同轮可连续拒绝多个工具。拒绝也要逐个记录结果，但没有 tool_pending 和实际扣账。
_TURN_START = frozenset({"summary_pending", "summary_done", "model_pending", "stopped"})
TRANSITIONS: dict[Phase | None, frozenset[str]] = {
    None: frozenset({"ready"}),
    "ready": _TURN_START,
    "revising": _TURN_START,
    "summary_pending": frozenset({"summary_done"}),
    "summary_done": frozenset({"model_pending", "tools_pending", "stopped"}),
    # 已计量的混合工具回复在入队前整轮作废。只有明确的单步纠错可回到 ready。
    "model_pending": frozenset({"tools_pending", "output_check", "ready", "stopped"}),
    "tools_pending": frozenset({"tool_pending", "tools_pending", "tools_done", "stopped"}),
    "tool_pending": frozenset({"waiting_approval", "tools_pending", "tools_done"}),
    "waiting_approval": frozenset({"tool_pending"}),
    "tools_done": frozenset({"ready", "output_check", "stopped"}),
    "output_check": frozenset({"revising", "output_ready", "stopped"}),
    "output_ready": frozenset({"completed"}),
}


class Execution(BaseModel):
    """工具参数留在 assistant 消息。用轮次、调用顺序和结果数确定当前位置。"""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    phase: Phase
    # 旧 v2 缺少运行契约，仍能读取，但不能把默认值当作已验证过的状态。
    runtime_key: str | None = None
    parallelism: int = Field(default=1, ge=1, le=4)
    family: Family | None = None
    child: ChildLink | None = None
    operation_id: str | None = None
    approval_granted: bool | None = None
    blocked_calls: tuple[str, ...] = ()
    last_schema_chars: NonNegativeInt | None = None
    turn: NonNegativeInt
    tool_ids: tuple[str, ...] = ()
    completed_tools: NonNegativeInt = 0
    reply_tokens: NonNegativeInt | None = None
    pause_on_submit: bool = False
    answer_only: bool = False
    revising: bool = False
    compacted: bool = False
    closing_base: NonNegativeInt | None = None
    timeout: bool = False
    arm: str | None = None
    policy_stage: str | None = None
    submitted: bool = False
    limited: bool = False
    retry: bool = False
    unresolved: tuple[str, ...] = ()
    final_answer: str | None = None

    @property
    def next_action(self) -> str:
        return "review" if self.unresolved else NEXT_ACTION[self.phase]

    @property
    def pending_ids(self) -> tuple[str, ...]:
        """包括正在执行、结果尚未确认的调用。能否派发由 next_action 决定。"""
        return self.tool_ids[self.completed_tools :]

    @property
    def current_tool_id(self) -> str | None:
        return self.pending_ids[0] if self.pending_ids else None

    @model_validator(mode="after")
    def validate_phase(self) -> Self:
        if self.family is not None and (
            self.phase != "tool_pending"
            or self.child
            or self.operation_id
            or self.parallelism < 2
            or self.completed_tools
            or len(self.tool_ids) != len(self.family.members)
        ):
            raise ValueError("并发检查点与待派生队列不一致")
        if self.child and (
            self.phase != "tool_pending"
            or self.approval_granted is False
            or len(self.child.binding) != 64
            or len(self.child.child_digest) != 64
        ):
            raise ValueError("子会话与执行状态不一致")
        if self.operation_id is not None:
            if self.phase not in ("waiting_approval", "tool_pending"):
                raise ValueError("操作绑定与执行位置不符")
            if (self.phase == "tool_pending") != (self.approval_granted is not None):
                raise ValueError("审批决定与执行位置不符")
        elif self.approval_granted is not None:
            raise ValueError("审批没有原始操作绑定")
        if self.phase in QUEUE_PHASES:
            if (
                not self.tool_ids
                or "" in self.tool_ids
                or len(set(self.tool_ids)) != len(self.tool_ids)
            ):
                raise ValueError("本轮工具编号为空或重复")
            if self.completed_tools > len(self.tool_ids):
                raise ValueError("工具进度越界")
            if (self.phase == "tools_done") != (not self.pending_ids):
                raise ValueError("工具阶段与待处理数量不符")
        elif self.tool_ids or self.completed_tools:
            raise ValueError("当前阶段不应携带工具队列")
        if (self.final_answer is not None) != (self.phase in {"output_ready", "completed"}):
            raise ValueError("只有检查通过的阶段可保存最终回答")
        return self

    def check_session(
        self, turn: int, messages: list[dict[str, Any]], status: str, reason: str | None
    ) -> None:
        """核对跨表关系。工具尚未全部返回时，不能用完整对话的校验规则。"""
        if self.turn != turn:
            raise ValueError("轮次与执行位置不一致")
        if self.phase == "untracked":
            return
        terminal = self.phase in {"completed", "stopped"}
        expected = self.phase if terminal or self.phase == "waiting_approval" else "running"
        if status != expected or terminal != (reason is not None):
            raise ValueError("执行阶段与会话状态不一致")
        if (reason == "completed") != (self.phase == "completed"):
            raise ValueError("停止原因与执行阶段不一致")
        if self.phase in QUEUE_PHASES:
            at = len(messages) - self.completed_tools - 1
            if at < 0 or messages[at].get("role") != "assistant":
                raise ValueError("缺少工具请求消息")
            ids = tuple(c["id"] for c in messages[at].get("tool_calls", []))
            results = messages[at + 1 :]
            if (
                ids != self.tool_ids
                or any(m.get("role") != "tool" for m in results)
                or tuple(m.get("tool_call_id") for m in results) != ids[: self.completed_tools]
            ):
                raise ValueError("工具请求或结果顺序与检查点不一致")
        if self.phase in {"output_check", "output_ready"} and (
            not messages
            or messages[-1].get("role") != "assistant"
            or messages[-1].get("tool_calls")
        ):
            raise ValueError("缺少待检查的模型回复")
        if self.phase == "revising" and (
            not self.revising or not messages or messages[-1].get("role") != "user"
        ):
            raise ValueError("缺少改写请求")
