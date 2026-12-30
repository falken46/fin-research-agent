"""每次主循环独享的进度。只在明确的动作边界提交，不修改模型输入和事件流。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from harness.checkpoint import CheckpointError
from harness.execution import QUEUE_PHASES, TRANSITIONS, Execution, Phase
from harness.family_store import FamilyStore, HaltBatch

if TYPE_CHECKING:
    from harness.budget_policy import Control
    from harness.contracts import ModelReply, ToolResult
    from harness.session import Session, SessionStore


@dataclass
class LoopProgress:
    session: Session
    store: SessionStore | None
    control: Control | None
    pause_on_submit: bool
    parent: Session | None = None
    family: FamilyStore | None = None
    parallelism: int = 1
    runtime_key: str | None = None
    answer_only: bool = False
    revising: bool = False
    timeout: bool = False
    closing_base: int | None = None
    compacted: bool = False
    tool_ids: tuple[str, ...] = ()
    completed_tools: int = 0
    reply_tokens: int | None = None
    unresolved: tuple[str, ...] = ()

    def save(
        self,
        phase: Phase,
        *,
        reason: str | None = None,
        answer: str | None = None,
        operation_id: str | None = None,
        approval_granted: bool | None = None,
    ) -> None:
        if self.store is None:
            return
        s, control = self.session, self.control
        previous = s.execution.phase if s.execution else None
        if phase not in TRANSITIONS.get(previous, ()):
            raise CheckpointError(f"非法执行顺序 {previous} → {phase}")
        first = previous is None
        queue = phase in QUEUE_PHASES
        status = phase if phase in {"completed", "stopped", "waiting_approval"} else "running"
        try:
            s.execution = Execution(
                phase=phase,
                parallelism=self.parallelism,
                runtime_key=self.runtime_key,
                operation_id=operation_id,
                approval_granted=approval_granted,
                blocked_calls=tuple(sorted(control.blocked)) if control else (),
                last_schema_chars=getattr(control, "last_chars", None),
                turn=s.turn,
                tool_ids=self.tool_ids if queue else (),
                completed_tools=self.completed_tools if queue else 0,
                reply_tokens=self.reply_tokens if queue else None,
                pause_on_submit=self.pause_on_submit,
                answer_only=self.answer_only,
                revising=self.revising,
                compacted=self.compacted,
                timeout=self.timeout,
                closing_base=self.closing_base,
                arm=control.policy.arm if control else None,
                policy_stage=getattr(control, "stage", None) or getattr(control, "focus", None),
                submitted=bool(control and control.submitted),
                limited=bool(control and control.limited),
                retry=bool(control and control.retry),
                unresolved=self.unresolved,
                final_answer=answer,
            )
            if self.family:
                self.family.save(s, status, reason)
                return
            kwargs = {"parent": self.parent} if self.parent is not None else {}
            self.store.save(s, status=status, stop_reason=reason, create_only=first, **kwargs)
        except HaltBatch:
            raise
        except Exception as exc:
            # 不能把存储故障当作普通工具错误吞掉，尤其是子会话的写入故障。
            raise CheckpointError(f"保存 {phase} 失败，执行已中止") from exc

    def restore(self, saved: Execution) -> None:
        """只恢复可在请求之间使用的状态。未结算调用不能进入本路径。"""
        self.answer_only = saved.answer_only
        self.revising = saved.revising
        self.timeout = saved.timeout
        self.compacted = saved.compacted
        self.closing_base = saved.closing_base
        self.tool_ids = saved.tool_ids
        self.completed_tools = saved.completed_tools
        self.reply_tokens = saved.reply_tokens
        if self.control:
            self.control.submitted = saved.submitted
            self.control.limited = saved.limited
            self.control.retry = saved.retry
            self.control.blocked = set(saved.blocked_calls)
            from harness.budget_stages import StagedControl

            if isinstance(self.control, StagedControl):
                self.control.last_chars = saved.last_schema_chars

    def unknown_model_usage(self) -> None:
        key = f"model:{self.session.turn}"
        if key not in self.unresolved:
            self.unresolved += (key,)

    def before_summary(self) -> None:
        self.save("summary_pending")

    def after_context(self, compacted: bool, tokens_before: int) -> None:
        self.compacted = compacted
        last = self.session.execution
        if last and last.phase == "summary_pending":
            if tokens_before == self.session.budget.used_tokens:
                self.unresolved += (f"summary:{self.session.turn}",)
            self.save("summary_done")
        elif compacted:
            self.save("summary_done")

    def start_tools(self, reply: ModelReply) -> None:
        self.tool_ids = tuple(call.id for call in reply.tool_calls)
        self.completed_tools = 0
        self.reply_tokens = reply.usage.prompt_tokens + reply.usage.completion_tokens
        self.save("tools_pending")

    def approval(self, binding: str, granted: bool | None) -> None:
        old = self.session.execution
        if old and old.phase == "waiting_approval":
            if old.operation_id != binding:
                raise CheckpointError("审批内容与原调用不一致")
            if granted is None:
                return  # 重新询问时沿用同一等待位置，不重新扣账。
        self.save(
            "waiting_approval" if granted is None else "tool_pending",
            operation_id=binding,
            approval_granted=granted,
        )

    def tool_returned(self, result: ToolResult) -> None:
        state = self.session.execution
        if state and state.child:
            link = state.child
            self.unresolved += tuple(f"child:{link.child_id}:{k}" for k in link.unresolved)
        if result.error and result.error.code in {"timeout", "tool_error"}:
            # 线程可能仍在运行，或写出后才抛错。结果异常不能证明操作未生效。
            call_id = self.tool_ids[self.completed_tools]
            self.unresolved += (f"tool:{self.session.turn}:{call_id}",)
        self.completed_tools += 1
        self.save("tools_done" if self.completed_tools == len(self.tool_ids) else "tools_pending")
