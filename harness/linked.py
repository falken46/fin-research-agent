"""单层顺序派生的联合检查点。持有父锁并按父、子顺序取锁时使用。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from typing import TYPE_CHECKING

from harness.checkpoint import CheckpointError
from harness.execution import ChildLink

if TYPE_CHECKING:
    from harness.session import Session


def _binding(parent: Session, child: Session, link: ChildLink) -> str:
    state = parent.execution
    if (
        not state
        or state.phase != "tool_pending"
        or not state.runtime_key
        or parent.parent_id
        or parent.budget.parent
        or child.parent_id != parent.id
        or child.id != f"{parent.id}-sub{parent.subagents_spawned}"
        or link.child_id != child.id
        or child.budget.parent is not parent.budget
        or not child.execution
        or child.execution.child
        or child.subagents_spawned
        or child.profile != parent.profile
        or child.snapshot_sha != parent.snapshot_sha
    ):
        raise CheckpointError("父子执行关系不符")
    from harness.resume import saved_calls

    call = saved_calls(parent)[state.completed_tools]
    if call.name != "spawn_subagent" or call.id != state.current_tool_id:
        raise CheckpointError("父任务的派生位置不符")
    values = [
        "linked-child-v1",
        parent.id,
        parent.turn,
        state.runtime_key,
        state.completed_tools,
        asdict(call),
        state.operation_id,
        state.approval_granted,
        child.id,
        child.prompt_version,
        child.execution.runtime_key,
        sorted(child.enabled_tools),
        link.tokens_before,
        link.tools_before,
        asdict(link.usage_before),
    ]
    return hashlib.sha256(
        json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def _totals(parent: Session, child: Session, link: ChildLink) -> None:
    shared, own = parent.budget, child.budget
    if (
        shared.used_tokens != link.tokens_before + own.used_tokens
        or shared.used_tool_calls != link.tools_before + own.used_tool_calls
        or own.used_tokens != child.usage.prompt_tokens + child.usage.completion_tokens
        or own.max_tool_calls != shared.max_tool_calls
        or own.max_session_tokens != shared.max_session_tokens
        or own.context_budget_tokens != shared.context_budget_tokens
    ):
        raise CheckpointError("父子任务用量无法核对")


def joined(parent: Session, child: Session, digest: str, *, first: bool) -> Session:
    """用派生前的累计量加上子任务绝对用量，不以重启次数累计。"""
    state = parent.execution
    if not state or (state.child is None) != first:
        raise CheckpointError("子任务提交顺序不符")
    if first:
        if child.budget.used_tokens or child.budget.used_tool_calls:
            raise CheckpointError("子任务首次提交已有用量")
        link = ChildLink(
            child_id=child.id,
            child_digest=digest,
            tokens_before=parent.budget.used_tokens,
            tools_before=parent.budget.used_tool_calls,
            usage_before=parent.usage,
            unresolved=child.execution.unresolved,
        )
        link = link.model_copy(update={"binding": _binding(parent, child, link)})
    else:
        link = state.child
        if link.binding != _binding(parent, child, link):
            raise CheckpointError("子任务的执行绑定已变化")
        link = link.model_copy(
            update={"child_digest": digest, "unresolved": child.execution.unresolved}
        )
    _totals(parent, child, link)
    return replace(
        parent,
        execution=state.model_copy(update={"child": link}),
        usage=link.usage_before + child.usage,
    )


def validate(parent: Session, child: Session) -> None:
    link = parent.execution.child
    if not link or link.binding != _binding(parent, child, link):
        raise CheckpointError("派生请求与原子任务不一致")
    _totals(parent, child, link)
    if (
        link.unresolved != child.execution.unresolved
        or parent.usage != link.usage_before + child.usage
    ):
        raise CheckpointError("父子会话汇总用量不符")
