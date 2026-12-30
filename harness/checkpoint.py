"""会话检查点的版本与字段契约。缺少运行字段时不套用新会话默认值。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, NonNegativeInt

from harness.contracts import Usage
from harness.execution import Execution

VERSION = 2


class CheckpointError(ValueError):
    """无法确认已有会话的运行状态。"""


@dataclass(frozen=True)
class SessionHistory:
    """新旧库都可读取的历史信息。没有预算，不能直接交给 Agent 执行。"""

    id: str
    parent_id: str | None
    profile: str
    snapshot_sha: str
    prompt_version: str
    plan: list[dict[str, str]]
    enabled_tools: frozenset[str]
    turn: int
    usage: Usage
    status: str
    stop_reason: str | None
    messages: list[dict[str, Any]]
    approvals: list[dict[str, Any]]


class BudgetState(BaseModel):
    """用量可以超过上限，必须按原值保留。父预算是同一保存时刻的快照。"""

    model_config = ConfigDict(strict=True, extra="forbid", from_attributes=True)

    max_turns: NonNegativeInt
    max_tool_calls: NonNegativeInt
    max_session_tokens: NonNegativeInt
    context_budget_tokens: NonNegativeInt
    used_tool_calls: NonNegativeInt
    used_tokens: NonNegativeInt
    parent: BudgetState | None


class CheckpointV1(BaseModel):
    """原 sessions/messages 表之外的运行状态。审批表按调用去重，这里保留原序列。"""

    model_config = ConfigDict(strict=True, extra="forbid", from_attributes=True)

    budget: BudgetState
    event_seq: NonNegativeInt
    invalid_streaks: dict[str, NonNegativeInt]
    rounds_since_plan_update: NonNegativeInt
    output_revisions: NonNegativeInt
    approvals: list[dict[str, Any]]
    context_baseline: tuple[NonNegativeInt, NonNegativeInt] | None
    compactions: NonNegativeInt
    subagents_spawned: NonNegativeInt


class Checkpoint(CheckpointV1):
    """v2 必须显式写入执行位置。单独调用 save 的普通会话可以没有运行阶段。"""

    execution: Execution | None
    compacted_question: str | None = None


def checksum(
    row: tuple,
    messages: list[tuple],
    approvals: list[tuple],
    payload: str,
    *,
    version: int = VERSION,
) -> str:
    """检查跨表混用、消息缺行和意外损坏，不作为身份验证。"""
    data = json.dumps(
        [version, row, messages, approvals, payload], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(data.encode("utf-8")).hexdigest()
