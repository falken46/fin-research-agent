"""同轮派生的持久化账目。子额度独占，汇总时始终从绝对数重建。"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, PositiveInt, model_validator

from harness.contracts import Usage

if TYPE_CHECKING:
    from harness.session import Session


class Member(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    child_id: str
    tokens: PositiveInt
    tools: PositiveInt
    digest: str = Field(pattern="^[a-f0-9]{64}$")
    usage: Usage
    used_tools: NonNegativeInt
    pending: bool
    phase: str

    @property
    def needs_review(self) -> bool:
        # 请求开始时允许同批的其他任务继续。重启后不能把在途请求视作未发出。
        from harness.execution import NEXT_ACTION

        return self.unsafe or NEXT_ACTION.get(self.phase, "review") in ("review", "await_approval")

    @property
    def used_tokens(self) -> int:
        return self.usage.prompt_tokens + self.usage.completion_tokens

    @property
    def unsafe(self) -> bool:
        return self.pending or self.used_tokens > self.tokens or self.used_tools > self.tools


class Family(BaseModel):
    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    binding: str = Field(pattern="^[a-f0-9]{64}$")
    base_tokens: NonNegativeInt
    base_tools: NonNegativeInt
    base_usage: Usage
    reserve: PositiveInt
    members: tuple[Member, ...]

    @model_validator(mode="after")
    def check_members(self) -> Self:
        ids = {m.child_id for m in self.members}
        if len(ids) < 2 or len(ids) != len(self.members) or self.base_tools < len(ids):
            raise ValueError("并发子任务数量或计次无效")
        return self

    def totals(self) -> tuple[int, int, Usage]:
        tokens, tools, usage = self.base_tokens, self.base_tools, self.base_usage
        for m in self.members:
            tokens += m.used_tokens
            tools += m.used_tools
            usage = usage + m.usage
        return tokens, tools, usage


def fingerprint(
    parent: Session, requests, allocations, reserve: int, base: tuple[int, int, Usage]
) -> str:
    state = parent.execution
    assert state
    b = parent.budget
    record = [
        "family-v1",
        parent.id,
        parent.turn,
        state.completed_tools,
        state.runtime_key,
        state.parallelism,
        parent.subagents_spawned,
        parent.snapshot_sha,
        parent.profile,
        b.max_tool_calls,
        b.max_session_tokens,
        b.max_turns,
        b.context_budget_tokens,
        [asdict(c) for c in requests],
        allocations,
        reserve,
        base[0],
        base[1],
        asdict(base[2]),
    ]
    return hashlib.sha256(
        json.dumps(record, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def shares(total: int, count: int) -> tuple[int, ...]:
    quanta, extra = divmod(total, count)
    return tuple(quanta + int(i < extra) for i in range(count))
