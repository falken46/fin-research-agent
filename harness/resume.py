"""恢复前的兼容性判断与取证。只由持有会话锁的主循环调用。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import TYPE_CHECKING

from harness.budget_policy import BudgetPolicy
from harness.budget_probe import remaining
from harness.budget_stages import StagedPolicy
from harness.checkpoint import CheckpointError
from harness.contracts import ToolCall
from harness.delivery import delivery_error
from harness.events import FanOut, JsonlTrace, emit

if TYPE_CHECKING:
    from harness.loop import Agent
    from harness.session import Session


def _name(obj):
    obj = obj if hasattr(obj, "__qualname__") else type(obj)
    return f"{obj.__module__}.{obj.__qualname__}"


def _hooks(registry):
    if not registry:
        return []
    return [
        [_name(fn) for fn in group]
        for group in (registry.before_tool, registry.after_tool, registry.before_output)
    ]


def runtime_key(agent: Agent, session: Session, tools: list[dict]) -> str:
    """仅保留明确的契约摘要。变更不可兼容的循环语义时提升版本号。"""
    dispatcher = agent.dispatcher
    policy = dispatcher.policy
    settings = getattr(agent.model, "settings", None)
    specs = [agent.registry.get(t["function"]["name"]) for t in tools]
    contract = {
        "version": 2,
        "prompt": agent.system_prompt,
        "profile": session.profile,
        "prompt_version": session.prompt_version,
        "snapshot": session.snapshot_sha,
        "enabled": sorted(session.enabled_tools),
        "tools": tools,
        "risks": [(s.risk, s.timeout_s, _name(s.handler)) for s in specs],
        "config": {
            k: str(dispatcher.config.get(k))
            for k in ("database", "snapshot_sha", "offload", "outbox")
        },
        "permissions": (policy.default, [asdict(r) for r in policy.rules]) if policy else None,
        "approval": _name(dispatcher.approval),
        "hooks": [_hooks(agent.hooks), _hooks(dispatcher.hooks)],
        "model": _name(agent.model),
        "evidence_close": _name(agent.evidence_close),
        "verify_delivery": _name(agent.verify_delivery),
        "options": {
            k: getattr(settings, k, None)
            for k in ("model", "base_url", "thinking", "reasoning_effort")
        },
        "context": _name(agent.context),
        "summarizer": _name(getattr(agent.context, "summarizer", None)),
        "policy": _name(agent.budget_policy),
        "parameters": asdict(agent.budget_policy) if agent.budget_policy else None,
        "probe": asdict(agent.budget_probe) if agent.budget_probe else None,
    }
    if agent.step_request:
        contract["step_request"] = _name(agent.step_request)
        if agent.first_dispatch:
            contract["first_dispatch"] = _name(agent.first_dispatch)
        if agent.retry_mixed_step:
            contract["retry_mixed_step"] = True
        if agent.wait_for_sibling:
            contract["wait_for_sibling"] = True
        if not agent.adjust_parent_reserve:
            contract["adjust_parent_reserve"] = False
        if agent.local_close_plan:
            contract["local_close_plan"] = _name(agent.local_close_plan)
    if agent.parallel_subagents != 1:
        contract["parallel_subagents"] = agent.parallel_subagents
        contract["child_prompts"] = [s.child_prompt for s in specs]
    raw = json.dumps(contract, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def decision(agent: Agent, s: Session, *, request_approval: bool = False) -> tuple[str, str]:
    state = s.execution
    if state is None or state.phase == "untracked":
        return "review", "untracked"
    if request_approval and state.phase != "waiting_approval":
        raise CheckpointError("当前操作不在等待审批，未执行")
    if state.unresolved or (
        state.next_action == "review"
        and not state.operation_id
        and not state.child
        and not state.family
    ):
        return "review", "unconfirmed"
    if state.phase == "waiting_approval":
        if not request_approval:
            return "await_approval", "approval_required"
        if not state.operation_id:
            return "review", "missing_binding"
    if s.parent_id or s.budget.parent:
        parent = agent._linked_parent
        if not parent or parent.id != s.parent_id or s.budget.parent is not parent.budget:
            return "review", "linked_budget"
    if state.phase in ("output_ready", "completed") and delivery_error(state.final_answer):
        return "review", "invalid_delivery"
    if state.phase in ("completed", "stopped"):
        return state.next_action, "terminal"
    if not state.runtime_key:
        return "review", "missing_contract"
    # 实验专用控制器还有独立的计算表、错误恢复等状态，不能猜测。
    if agent.budget_policy and type(agent.budget_policy) not in (BudgetPolicy, StagedPolicy):
        return "review", "unsupported_controller"
    if state.parallelism != agent.parallel_subagents:
        return "review", "runtime_changed"
    if state.runtime_key != runtime_key(agent, s, agent.registry.schemas(s.enabled_tools)):
        return "review", "runtime_changed"
    if state.phase == "waiting_approval":
        return "request_approval", "approval_requested"
    if state.family:
        if any(m.needs_review for m in state.family.members):
            return "review", "unconfirmed"
        return "resume_batch", "family_checkpoint"
    if state.child:
        return "resume_child", "child_checkpoint"
    if state.phase == "tool_pending":
        return "check_receipt", "receipt_pending"
    return state.next_action, "checkpoint"


def saved_calls(s: Session) -> tuple[ToolCall, ...]:
    """读取原始参数，结果与请求序号已经在 SessionStore.load 校验。"""
    e = s.execution
    message = s.messages[-1 - e.completed_tools]
    try:
        calls = tuple(
            ToolCall(item["id"], item["function"]["name"], item["function"]["arguments"])
            for item in message["tool_calls"]
        )
        if not all(isinstance(c.name, str) and isinstance(c.arguments, str) for c in calls):
            raise ValueError
        return calls
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckpointError("检查点工具参数不完整") from exc


def sync_trace(sink, s: Session) -> None:
    """trace 可能领先 SQLite。追加序号从较新位置继续，损坏的尾行须先核对。"""
    if isinstance(sink, FanOut):
        for child in sink.sinks:
            sync_trace(child, s)
    if isinstance(sink, JsonlTrace):
        path = sink.path_of(s.parent_id or s.id)
        if not path.is_file():
            return
        try:
            with path.open(encoding="utf8") as trace:
                for line in trace:
                    if not line.endswith("\n"):
                        raise ValueError
                    event = json.loads(line)
                    if event["session_id"] == s.id:
                        s.event_seq = max(s.event_seq, event["seq"])
        except (TypeError, ValueError, KeyError) as exc:
            raise CheckpointError("轨迹不完整，请先核对") from exc


def record(sink, s: Session, action: str, reason: str, *, result: str | None = None):
    tokens, calls = remaining(s)
    emit(
        sink,
        s,
        "resume_result" if result else "resume_decision",
        phase=s.execution.phase if s.execution else "untracked",
        action=action,
        reason=reason,
        remaining_tokens=tokens,
        remaining_tools=calls,
        result=result,
    )
