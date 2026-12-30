"""子 Agent。docs/architecture.md §5.8。

迁移状态：mini-claude-code 的 spawn_subagent 复制了一份主循环（Anthropic 格式），子 Agent 的工具
从全局注册表按名单过滤。本模块改为：
- 调用同一个 Agent.run，不复制循环代码；子 Agent 与主 Agent 只差会话、system prompt 与批准方式
- 隔离的只有消息历史：子会话从只含任务的历史开始，主会话只收到结论与产物编号
- 不隔离的：权限规则、数据快照、产物存储、事件流；token 与工具调用数计入主会话预算
- 工具 = 主会话可用工具 − 导出 − 派生，再与参数 tools 取交集（不能导出，不能再派生，防递归）
- 批准提供者固定为自动拒绝：子任务中途没有人可问，有副作用的动作留给主 Agent
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from harness.approval import AutoDeny
from harness.checkpoint import CheckpointError
from harness.context import collect_artifacts
from harness.contracts import RunResult, ToolContext, ToolResult
from harness.events import emit
from harness.session import Budget, Session
from harness.tools import ToolSpec

if TYPE_CHECKING:
    from harness.loop import Agent
    from harness.tools import Registry

EXCLUDED_TOOLS = frozenset({"export_report", "spawn_subagent"})
SUBAGENT_MAX_TURNS = 10
MAX_TASK_CHARS = 2000
# 子 Agent 要跑多轮模型调用，超时远大于普通工具；轮数上限（10）才是主要约束
SUBAGENT_TIMEOUT_S = 900


class SpawnSubagentArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: str = Field(
        min_length=1,
        max_length=MAX_TASK_CHARS,
        description="交给子 Agent 的完整任务：写清公司、指标、年份与需要返回的结论",
    )
    tools: list[str] | None = Field(
        default=None,
        max_length=20,
        description="子 Agent 可用的工具；缺省为当前可用工具去掉 export_report 与 spawn_subagent",
    )


def child_tools(
    parent_tools: frozenset[str], requested: list[str] | None, registry: Registry | None = None
) -> frozenset[str]:
    """requested 里有主会话不可用、或子 Agent 不允许的工具时抛 ValueError。"""
    allowed = parent_tools - EXCLUDED_TOOLS
    if registry is not None:
        allowed = frozenset(
            t for t in allowed if (spec := registry.get(t)) and spec.risk != "export"
        )
    if requested is None:
        return allowed
    refused = sorted(set(requested) - allowed)
    if refused:
        raise ValueError(f"子 Agent 不能使用 {refused}；可选：{sorted(allowed)}")
    return frozenset(requested)


def child_session(parent: Session, tools: frozenset[str], prompt_version: str) -> Session:
    parent.subagents_spawned += 1
    limits = parent.budget
    return Session(
        id=f"{parent.id}-sub{parent.subagents_spawned}",
        profile=parent.profile,
        parent_id=parent.id,
        enabled_tools=tools,
        budget=Budget(
            max_turns=SUBAGENT_MAX_TURNS,
            max_tool_calls=limits.max_tool_calls,
            max_session_tokens=limits.max_session_tokens,
            context_budget_tokens=limits.context_budget_tokens,
            parent=limits,
        ),
        snapshot_sha=parent.snapshot_sha,
        prompt_version=prompt_version,
    )


def run_subagent(
    agent: Agent, system_prompt: str, parent: Session, args: SpawnSubagentArgs
) -> ToolResult:
    try:
        tools = child_tools(parent.enabled_tools, args.tools, agent.registry)
    except ValueError as exc:
        return ToolResult.failure("invalid_arguments", str(exc))
    prompt_version = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()[:12]
    child = child_session(parent, tools, prompt_version)
    if agent.budget_policy:
        tools = tools - {agent.budget_policy.submit}
        child.enabled_tools = tools
    emit(agent.events, parent, "subagent_started", child_session_id=child.id, task=args.task,
         tools=sorted(tools))  # fmt: skip

    runner = _runner(agent, system_prompt, parent)
    result = runner.run(child, args.task)
    if runner._linked_parent is None:
        parent.usage = parent.usage + child.usage
    emit(
        agent.events,
        parent,
        "subagent_finished",
        child_session_id=child.id,
        stop_reason=result.stop_reason,
        artifact_ids=collect_artifacts(child.messages),
    )
    return _child_result(child, result)


def _child_result(child: Session, result: RunResult) -> ToolResult:
    if not result.succeeded:
        return ToolResult.failure(
            "subagent_incomplete",
            f"子 Agent 未完成（停止原因：{result.stop_reason}）",
            retryable=False,
        )
    return ToolResult.success(
        {
            "summary": result.answer,
            "artifact_ids": collect_artifacts(child.messages),
            "session_id": child.id,
        }
    )


def _runner(agent: Agent, system_prompt: str, parent: Session) -> Agent:
    return replace(
        agent,
        system_prompt=system_prompt,
        dispatcher=agent.dispatcher.with_approval(AutoDeny()),
        _linked_parent=parent if agent.store is not None and parent.execution else None,
    )


def resume_subagent(
    agent: Agent, system_prompt: str, parent: Session, args: SpawnSubagentArgs
) -> ToolResult | None:
    """父锁已持有。只接回联合提交过的那个子会话，不从头派生。"""
    from harness import resume as recovery

    link = parent.execution.child
    runner = _runner(agent, system_prompt, parent)
    with agent.store.exclusive(link.child_id):
        try:
            child = agent.store.load(link.child_id, parent=parent)
            tools = child_tools(parent.enabled_tools, args.tools, agent.registry)
        except (KeyError, ValueError) as exc:
            raise CheckpointError("父子检查点或工具范围无法核对") from exc
        if agent.budget_policy:
            tools = tools - {agent.budget_policy.submit}
        state = child.execution
        if (
            tools != child.enabled_tools
            or child.budget.max_turns != SUBAGENT_MAX_TURNS
            or child.prompt_version != hashlib.sha256(system_prompt.encode()).hexdigest()[:12]
            or state.runtime_key
            != recovery.runtime_key(runner, child, runner.registry.schemas(tools))
        ):
            raise CheckpointError("子会话运行配置已变化")
        recovery.sync_trace(runner.events, child)
        action, reason = recovery.decision(runner, child)
        recovery.record(runner.events, child, action, reason)
        if action in {"review", "await_approval"}:
            result = RunResult(child.id, "needs_review")
        elif action in {"done", "stop"}:
            result = RunResult(child.id, child.stop_reason, state.final_answer)
        else:
            result = runner._drive(child, None, state.pause_on_submit)
        recovery.record(runner.events, child, action, reason, result=result.stop_reason)
        if (
            result.stop_reason in {"needs_review", "awaiting_approval"}
            or child.execution.unresolved
        ):
            return None
        return _child_result(child, result)


def register_subagent_tool(registry: Registry, agent: Agent, system_prompt: str) -> None:
    """在 Agent 建好之后注册：工具列表在每次运行开始时才读取，晚注册不影响。"""

    def spawn_subagent(args: SpawnSubagentArgs, ctx: ToolContext) -> ToolResult:
        return run_subagent(agent, system_prompt, ctx.session, args)

    registry.register(
        ToolSpec(
            "spawn_subagent",
            "把一个独立子任务交给子 Agent，在单独的上下文里完成，只返回结论与产物编号。"
            "适合按公司或按组拆分、中间数据量大的任务。子 Agent 不能导出报告，也不能再派生。",
            SpawnSubagentArgs,
            spawn_subagent,
            "meta",
            SUBAGENT_TIMEOUT_S,
            child_prompt=system_prompt,
        )
    )
