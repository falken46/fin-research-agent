"""同库并发子任务。锁只覆盖写库与父账本更新，模型和工具运行不持有此锁。"""

from __future__ import annotations

from dataclasses import replace
from threading import Condition, Event, RLock
from typing import TYPE_CHECKING

from harness.checkpoint import CheckpointError
from harness.db import connect
from harness.family_state import Family, Member, fingerprint

if TYPE_CHECKING:
    from harness.session import Session, SessionStore


class HaltBatch(Exception):
    """已有未结费用或未知副作用，暂停所有尚未开始的请求。"""


def member(s: Session, digest: str) -> Member:
    b = s.budget
    if (
        b.parent is not None
        or s.usage.prompt_tokens + s.usage.completion_tokens != b.used_tokens
        or not s.execution
        or s.execution.child
        or s.execution.family
        or s.subagents_spawned
        or not s.parent_id
    ):
        raise CheckpointError("并发子会话的预算与进度不一致")
    return Member(
        child_id=s.id,
        digest=digest,
        usage=s.usage,
        used_tools=b.used_tool_calls,
        tokens=b.max_session_tokens,
        tools=b.max_tool_calls,
        pending=bool(s.execution.unresolved),
        phase=s.execution.phase,
    )


def _combined(parent: Session, family: Family) -> Session:
    tokens, tools, usage = family.totals()
    state = parent.execution.model_copy(update={"phase": "tool_pending", "family": family})
    return replace(
        parent,
        execution=state,
        usage=usage,
        budget=replace(parent.budget, used_tokens=tokens, used_tool_calls=tools),
    )


class FamilyStore:
    def __init__(self, store: SessionStore, parent: Session):
        self.store = store
        self.parent = parent
        self.lock = RLock()
        self.halted = Event()
        self._changed = Condition(self.lock)
        # 只跟踪本进程已提交的在途请求，重启后绝不把旧的 pending 当作活线程。
        self._inflight: dict[str, str] = {}

    def halt(self) -> None:
        with self._changed:
            self.halted.set()
            self._changed.notify_all()

    def _publish(self, merged: Session) -> None:
        # 仅在事务成功提交后改变父对象，绝不能把兄弟线程未落盘的用量加进来。
        self.parent.execution = merged.execution
        self.parent.budget.used_tokens = merged.budget.used_tokens
        self.parent.budget.used_tool_calls = merged.budget.used_tool_calls
        self.parent.usage = merged.usage
        self.parent.subagents_spawned = merged.subagents_spawned

    def begin(self, children: list[Session], calls, reserve: int) -> None:
        s = self.parent
        parent = replace(s, subagents_spawned=s.subagents_spawned + len(children))
        base = (s.budget.used_tokens, s.budget.used_tool_calls + len(children), s.usage)
        with connect(self.store.db_path) as con:
            members = tuple(
                member(c, self.store._write(con, c, "running", None, True)) for c in children
            )
            quotas = [(m.child_id, m.tokens, m.tools) for m in members]
            group = Family(
                binding=fingerprint(parent, calls, quotas, reserve, base),
                members=members,
                reserve=reserve,
                base_tokens=base[0],
                base_tools=base[1],
                base_usage=base[2],
            )
            merged = _combined(parent, group)
            self.store._write(con, merged, "running", None, False)
        self._publish(merged)

    def save(self, child: Session, status: str, reason: str | None) -> None:
        with self.lock:
            group = self.parent.execution.family
            if self.halted.is_set() and child.execution.phase in {
                "model_pending",
                "tool_pending",
                "summary_pending",
            }:
                raise HaltBatch
            current = next((m for m in group.members if m.child_id == child.id), None)
            if not current or child.parent_id != self.parent.id:
                raise CheckpointError("子任务不在当前批次")
            try:
                with connect(self.store.db_path) as con:
                    digest = self.store._write(con, child, status, reason, False)
                    updated = member(child, digest)
                    if (
                        (updated.tokens, updated.tools) != (current.tokens, current.tools)
                        or updated.used_tokens < current.used_tokens
                        or updated.used_tools < current.used_tools
                    ):
                        raise CheckpointError("子任务额度或累计用量回退")
                    members = tuple(updated if m.child_id == child.id else m for m in group.members)
                    merged = _combined(self.parent, group.model_copy(update={"members": members}))
                    self.store._write(con, merged, "running", None, False)
            except BaseException:
                self.halt()
                raise
            child.status, child.stop_reason = status, reason
            self._publish(merged)
            if updated.phase == "model_pending":
                self._inflight[child.id] = updated.digest
            elif updated.phase in {"ready", "revising", "completed", "stopped"}:
                self._inflight.pop(child.id, None)
            if updated.unsafe:
                self.halted.set()
            self._changed.notify_all()

    def wait_for_settlement(self, child: Session, minimum: int, timeout: float) -> str | None:
        """只等本轮正在请求的兄弟结清。这里不预分配，醒来后仍须走 extend。"""
        with self._changed:
            if self.halted.is_set():
                raise HaltBatch
            members = self.parent.execution.family.members
            current = next((m for m in members if m.child_id == child.id), None)
            if (
                not current
                or child.parent_id != self.parent.id
                or current.phase not in {"ready", "summary_done", "revising"}
                or current.unsafe
                or current.tokens != child.budget.max_session_tokens
                or current.used_tokens != child.budget.used_tokens
                or minimum <= 0
            ):
                raise CheckpointError("等待余额前的子任务账目不一致")
            # 只有 model_pending 可以成为等待对象。等额度的线程还没有发出请求，
            # 因此不能相互等待。一个请求进入下一轮时，旧的等待也即终止。
            targets = {
                m.child_id: m.digest
                for m in members
                if m.phase == "model_pending"
                and not m.unsafe
                and self._inflight.get(m.child_id) == m.digest
            }
            if not targets:
                return None

            def status() -> str:
                if self.halted.is_set():
                    raise HaltBatch
                available = possible = 0
                for m in self.parent.execution.family.members:
                    spare = m.tokens - max(1, m.used_tokens)
                    if m.phase == "completed" and not m.needs_review:
                        available += spare
                    elif (
                        m.child_id in targets
                        and self._inflight.get(m.child_id) == targets[m.child_id]
                        and not m.unsafe
                    ):
                        possible += spare
                if available >= minimum:
                    return "settled"
                if available + possible < minimum:
                    return "insufficient"
                return ""

            if status():
                return None
            # Condition 释放父账本锁，允许兄弟提交工具、用量和终态。总超时不随通知重置。
            return self._changed.wait_for(status, timeout=timeout) or "timeout"

    def extend(self, child: Session, minimum: int, desired: int) -> int:
        """只转让已完成、已结清成员的余额。父预留与工具额度保持不变。"""
        from harness.resume import saved_calls

        with self.lock:
            if self.halted.is_set():
                raise HaltBatch
            parent = self.parent
            calls = saved_calls(parent)
            self.validate(calls)
            group = parent.execution.family
            rows = {m.child_id: m for m in group.members}
            current = rows.get(child.id)
            if (
                not current
                or child.parent_id != parent.id
                or child.budget.max_session_tokens != current.tokens
                or current.phase not in {"ready", "summary_done", "revising"}
                or current.unsafe
                or not 0 < minimum <= desired
            ):
                raise CheckpointError("不能在此位置调整子任务额度")
            # 只按当前已提交的终态转让，等待过程中的估算不作可用余额。
            deltas = {}
            total = 0
            for m in group.members:
                if m.phase == "completed" and not m.needs_review:
                    spare = m.tokens - max(m.used_tokens, 1)
                    if spare > 0:
                        amount = min(spare, desired - total)
                        deltas[m.child_id] = -amount
                        total += amount
                        if total == desired:
                            break
            if total < minimum:
                return 0
            deltas[child.id] = total
            try:
                # 读回已提交版本。接收方内存里的 turn 可能已加一，不能提前提交。
                changed = {}
                for key, delta in deltas.items():
                    old = rows[key]
                    s = self.store.load(key, expected_digest=old.digest)
                    if s.parent_id != parent.id or member(s, old.digest) != old:
                        raise CheckpointError("转让前的子任务与账目不一致")
                    s.budget.max_session_tokens += delta
                    changed[key] = s
                with connect(self.store.db_path) as con:
                    for key, s in changed.items():
                        digest = self.store._write(con, s, s.status, s.stop_reason, False)
                        rows[key] = member(s, digest)
                    quotas = [(m.child_id, m.tokens, m.tools) for m in rows.values()]
                    base = (group.base_tokens, group.base_tools, group.base_usage)
                    binding = fingerprint(parent, calls, quotas, group.reserve, base)
                    new = group.model_copy(
                        update={"members": tuple(rows.values()), "binding": binding}
                    )
                    merged = _combined(parent, new)
                    self.store._write(con, merged, "running", None, False)
            except BaseException:
                self.halt()
                raise
            self._publish(merged)
            child.budget.max_session_tokens += total
            return total

    def validate(self, calls) -> None:
        parent = self.parent
        group = parent.execution.family
        b = parent.budget
        rows = group.members
        base = (group.base_tokens, group.base_tools, group.base_usage)
        quotas = [(m.child_id, m.tokens, m.tools) for m in rows]
        start = parent.subagents_spawned - len(rows) + 1
        if (
            start < 1
            or parent.parent_id
            or b.parent
            or any(m.child_id != f"{parent.id}-sub{start + i}" for i, m in enumerate(rows))
            or group.totals() != (b.used_tokens, b.used_tool_calls, parent.usage)
            or group.base_tokens + sum(m.tokens for m in rows) + group.reserve
            != b.max_session_tokens
            or group.base_tools + sum(m.tools for m in rows) + 1 != b.max_tool_calls
            or fingerprint(parent, calls, quotas, group.reserve, base) != group.binding
        ):
            raise CheckpointError("并发请求、配额或父会话汇总校验失败")
