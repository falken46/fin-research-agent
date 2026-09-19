"""分析计划。docs/architecture.md §5.6。

迁移自 mini-claude-code 的 TodoWrite：保留 todo_write / todo_update 两个工具、
「最多 20 项、同时只能有 1 项 in_progress」的校验和「连续 3 轮没更新就提醒」的机制。改动：
- 计划挂在会话上（Session.plan），不再是模块级全局列表 —— 原实现里主 Agent 与子 Agent 共享同一份
- 校验写进 Pydantic 参数模型，违反规则时由 dispatcher 作为 invalid_arguments 回传给模型
- 提醒由主循环以一条 user 消息追加在末尾（不插进前缀，保持缓存命中），提醒后重新计数
- 每次更新写 plan_updated 事件，trace 里能看到分析步骤的推进
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from harness.contracts import ToolContext, ToolResult
from harness.tools import Registry, ToolSpec

MAX_ITEMS = 20
REMIND_AFTER_ROUNDS = 3
PLAN_TOOLS = frozenset({"todo_write", "todo_update"})
REMINDER = "<reminder>分析计划里还有未完成的步骤，请先用 todo_update 更新进度再继续。</reminder>"
MARKERS = {"pending": "[ ]", "in_progress": "[>]", "completed": "[x]"}

type Status = Literal["pending", "in_progress", "completed"]


class TodoItem(BaseModel):
    id: str = Field(min_length=1, max_length=20)
    text: str = Field(min_length=1, max_length=200)
    status: Status = "pending"


class TodoWriteArgs(BaseModel):
    items: list[TodoItem] = Field(min_length=1, max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def _check(self) -> TodoWriteArgs:
        _validate([item.model_dump() for item in self.items])
        return self


class TodoUpdateArgs(BaseModel):
    id: str
    status: Status | None = None
    text: str | None = Field(default=None, max_length=200)


def _validate(items: list[dict[str, str]]) -> None:
    ids = [item["id"] for item in items]
    if len(ids) != len(set(ids)):
        raise ValueError("计划项编号不能重复")
    if sum(item["status"] == "in_progress" for item in items) > 1:
        raise ValueError("同一时间只能有一项 in_progress")


def render(plan: list[dict[str, str]]) -> str:
    if not plan:
        return "（暂无计划）"
    lines = [f"{MARKERS[item['status']]} #{item['id']}: {item['text']}" for item in plan]
    done = sum(item["status"] == "completed" for item in plan)
    return "\n".join(lines) + f"\n（已完成 {done}/{len(plan)}）"


def has_open_items(plan: list[dict[str, str]]) -> bool:
    return any(item["status"] != "completed" for item in plan)


def todo_write(args: TodoWriteArgs, ctx: ToolContext) -> ToolResult:
    ctx.session.plan = [item.model_dump() for item in args.items]
    ctx.emit("plan_updated", plan=ctx.session.plan)
    return ToolResult.success({"plan": render(ctx.session.plan)})


def todo_update(args: TodoUpdateArgs, ctx: ToolContext) -> ToolResult:
    plan = [dict(item) for item in ctx.session.plan]
    target = next((item for item in plan if item["id"] == args.id), None)
    if target is None:
        known = "、".join(item["id"] for item in plan) or "（计划为空，请先用 todo_write）"
        return ToolResult.failure("invalid_arguments", f"计划里没有编号 {args.id}；现有：{known}")
    if args.status is not None:
        target["status"] = args.status
    if args.text is not None:
        target["text"] = args.text
    try:
        _validate(plan)
    except ValueError as exc:
        return ToolResult.failure("invalid_arguments", str(exc))
    ctx.session.plan = plan
    ctx.emit("plan_updated", plan=plan)
    return ToolResult.success({"plan": render(plan)})


def after_round(session, called_tools: set[str]) -> str | None:
    """主循环每轮工具执行完后调用。需要提醒时返回提醒文本，由主循环追加到消息末尾。"""
    if called_tools & PLAN_TOOLS:
        session.rounds_since_plan_update = 0
        return None
    session.rounds_since_plan_update += 1
    if session.rounds_since_plan_update >= REMIND_AFTER_ROUNDS and has_open_items(session.plan):
        session.rounds_since_plan_update = 0
        return REMINDER
    return None


def register_planning_tools(registry: Registry) -> None:
    registry.register(
        ToolSpec(
            "todo_write",
            "写入完整的分析计划。涉及 3 步以上的分析先写计划；同一时间只能有一项 in_progress。",
            TodoWriteArgs,
            todo_write,
            "meta",
            5,
        )
    )
    registry.register(
        ToolSpec(
            "todo_update",
            "按编号更新计划中某一项的状态或文字。",
            TodoUpdateArgs,
            todo_update,
            "meta",
            5,
        )
    )
