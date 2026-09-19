"""人工批准。docs/architecture.md §5.3。

权限规则判为 ask 时，dispatcher 通过 ApprovalProvider 请求决定；没有配置提供者时一律拒绝。
在进程内同步等待；落库后退出、resume 恢复尚未实现。
子 Agent 固定使用 AutoDeny：子任务中途没有人可问，有副作用的动作留给主 Agent。
"""

from __future__ import annotations

import getpass
import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from harness.contracts import ToolCall

APPROVE_ANSWERS = {"y", "yes", "是", "批准"}


@dataclass(frozen=True)
class ApprovalRequest:
    session_id: str
    call: ToolCall
    reason: str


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
        answer = self.read("批准执行？[y/N] ").strip().lower()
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
