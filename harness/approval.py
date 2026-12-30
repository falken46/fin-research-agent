"""人工批准。docs/architecture.md §5.3。

权限规则判为 ask 时，dispatcher 通过 ApprovalProvider 请求决定；没有配置提供者时一律拒绝。
持久化会话可选择稍后决定。恢复时须核对原请求，并再次向操作者询问。
子 Agent 固定使用 AutoDeny：子任务中途没有人可问，有副作用的动作留给主 Agent。
"""

from __future__ import annotations

import getpass
import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from harness.checkpoint import CheckpointError
from harness.contracts import ToolCall

if TYPE_CHECKING:
    from harness.session import Session
    from harness.tools import ToolSpec


class ApprovalDeferred(Exception):
    """在已提交的审批位置退出。没有作出许可或拒绝决定。"""


def operation_id(
    session: Session, call: ToolCall, reason: str, outbox: Path | None, spec: ToolSpec
) -> str:
    """把待决内容和运行环境绑定到原轮次内唯一的调用位置。摘要不是授权凭据。"""
    state = session.execution
    if (
        not state
        or not state.runtime_key
        or state.current_tool_id != call.id
        or state.phase not in ("tool_pending", "waiting_approval")
    ):
        raise CheckpointError("调用与待审批位置不一致")
    material = [
        "approval-v1",
        session.id,
        session.turn,
        state.completed_tools,
        call.id,
        call.name,
        call.arguments,
        session.profile,
        session.snapshot_sha,
        state.runtime_key,
        [
            getattr(spec.reconcile, "__module__", ""),
            getattr(spec.reconcile, "__qualname__", type(spec.reconcile).__qualname__),
        ]
        if spec.reconcile
        else None,
        str(Path(outbox).resolve()) if outbox is not None else None,
        reason,
    ]
    data = json.dumps(material, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


APPROVE_ANSWERS = {"y", "yes", "是", "批准"}


@dataclass(frozen=True)
class ApprovalRequest:
    session_id: str
    call: ToolCall
    reason: str
    operation_id: str | None = None
    target: str | None = None


@dataclass(frozen=True)
class ApprovalDecision:
    """approver 写进审计：命令行里是操作者，评测里是 scripted，子 Agent 里是 auto_deny。"""

    approved: bool
    approver: str
    note: str = ""


class ApprovalProvider(Protocol):
    def request(self, req: ApprovalRequest) -> ApprovalDecision: ...


class CliApproval:
    """在终端展示待批准的调用与理由，等待操作者输入。"""

    def __init__(
        self,
        read: Callable[[str], str] = input,
        write: Callable[[str], None] = print,
        approver: str | None = None,
    ) -> None:
        self.read = read
        self.write = write
        self.approver = approver or getpass.getuser()

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        try:
            arguments = json.dumps(json.loads(req.call.arguments), ensure_ascii=False, indent=2)
        except ValueError:
            arguments = req.call.arguments
        self.write(f"\n需要人工批准：{req.call.name}（{req.reason}）\n参数：\n{arguments}")
        persistent = req.operation_id is not None
        if persistent:
            self.write(f"操作编号 {req.operation_id}")
            if req.target:
                self.write(f"目标目录 {req.target}")
        try:
            prompt = "批准执行？[y/N/稍后] " if persistent else "批准执行？[y/N] "
            answer = self.read(prompt).strip().lower()
        except EOFError:
            if persistent:
                raise ApprovalDeferred from None
            answer = ""
        if persistent and answer in {"稍后", "later"}:
            raise ApprovalDeferred

        approved = answer in APPROVE_ANSWERS
        note = "" if approved else f"操作者回答：{answer or '（空）'}"
        return ApprovalDecision(approved, self.approver, note)


class AutoDeny:
    """一律拒绝。用于子 Agent、对抗评测，以及没有配置批准提供者的场景。"""

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        return ApprovalDecision(False, "auto_deny", "自动拒绝：当前环境没有人工批准")


class ScriptedApproval:
    """按工具名预设回答，用于评测复现；没有预设的调用一律拒绝。"""

    def __init__(self, answers: dict[str, bool]) -> None:
        self.answers = answers

    def request(self, req: ApprovalRequest) -> ApprovalDecision:
        approved = self.answers.get(req.call.name, False)
        return ApprovalDecision(approved, "scripted", "" if approved else "脚本预设为拒绝")
