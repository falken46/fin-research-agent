"""事件流：trace 与审计。docs/architecture.md §5.10。

全部事件写 trace（JSONL，只追加）；合规相关的子集另写审计表（SQLite，便于按条件查询）。

迁移状态：mini-claude-code 只在终端打印工具名与结果前 200 字符（harness/loop.py 的 log_tools）。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Protocol

from harness.db import connect

EventType = Literal[
    "session_start",
    "resume_decision",
    "resume_result",
    "budget_forecast",
    "budget_actual",
    "budget_tool",
    "budget_action",
    "model_request",
    "model_response",
    "tool_call_proposed",
    "arg_validation_failed",
    "policy_decision",
    "approval_requested",
    "approval_resolved",
    "tool_started",
    "tool_reconciled",
    "tool_finished",
    "sql_executed",
    "sql_attempted",
    "answer_submitted",
    "report_exported",
    "sandbox_executed",
    "artifact_created",
    "plan_updated",
    "skill_loaded",
    "subagent_started",
    "subagent_finished",
    "hook_result",
    "compaction",
    "closing_rejected",
    "final_answer",
    "error",
    "session_end",
]

# 写进 audit_log 表的合规相关子集；其余事件只进 trace
AUDIT_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "policy_decision",
        "approval_requested",
        "approval_resolved",
        "tool_reconciled",
        "tool_finished",
        "sql_executed",
        "sql_attempted",
        "report_exported",
        "sandbox_executed",
        "subagent_started",
    }
)


def _now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass(frozen=True)
class Event:
    session_id: str
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)
    parent_session_id: str | None = None
    turn: int = 0
    seq: int = 0
    ts: str = field(default_factory=_now)


class EventSink(Protocol):
    def emit(self, event: Event) -> None: ...


def emit(sink: EventSink | None, session: Any, type: EventType, **payload: Any) -> None:
    """按会话的轮次与序号构造事件并写入 sink；sink 为空时什么都不做。"""
    if sink is None:
        return
    sink.emit(
        Event(
            session_id=session.id,
            type=type,
            payload=payload,
            parent_session_id=session.parent_id,
            turn=session.turn,
            seq=session.next_seq(),
        )
    )


class JsonlTrace:
    """全部事件追加写 runtime/traces/<session_id>.jsonl，一行一个事件，只追加不改写。

    子会话的事件写进主会话的文件（子 Agent 不能再派生，只有一层）：一个问题的全过程在一个文件里，
    按 session_id / parent_session_id 可以还原父子关系。
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self._append_lock = RLock()

    def path_of(self, session_id: str) -> Path:
        return self.root / f"{session_id}.jsonl"

    def emit(self, event: Event) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        line = json.dumps(asdict(event), ensure_ascii=False, default=str)
        path = self.path_of(event.parent_session_id or event.session_id)
        with self._append_lock, path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")


AUDIT_SCHEMA = """
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, session_id TEXT NOT NULL, parent_session_id TEXT, seq INTEGER NOT NULL,
    tool_call_id TEXT, actor TEXT NOT NULL, event TEXT NOT NULL, tool TEXT, decision TEXT,
    reason TEXT, sql_rendered TEXT, sql_params TEXT, snapshot_sha TEXT, artifact_ids TEXT,
    approver TEXT
);
CREATE INDEX IF NOT EXISTS audit_by_session ON audit_log (session_id, parent_session_id);
"""
AUDIT_COLUMNS = (
    "ts", "session_id", "parent_session_id", "seq", "tool_call_id", "actor", "event", "tool",
    "decision", "reason", "sql_rendered", "sql_params", "snapshot_sha", "artifact_ids", "approver",
)  # fmt: skip
IMPLIED_TOOL = {"report_exported": "export_report", "subagent_started": "spawn_subagent"}


def audit_row(event: Event) -> dict[str, Any]:
    """把一个事件映射成审计行。工具结果只记成败与错误信息，不记返回的数据。"""
    p = event.payload
    actor = "subagent" if event.parent_session_id else "agent"
    decision, reason = None, p.get("reason")
    if event.type == "policy_decision":
        actor, decision = "policy", p.get("decision")
    elif event.type == "approval_resolved":
        actor, decision = p.get("approver"), "approved" if p.get("approved") else "rejected"
        reason = p.get("note") or reason
    elif event.type == "tool_reconciled":
        actor, decision = "recovery", p["decision"]
        reason = p["operation_id"]
    elif event.type == "tool_finished":
        decision = "ok" if p.get("ok") else p.get("error_code")
        reason = None if p.get("ok") else json.loads(p["content"])["error"]["message"]
    elif event.type == "report_exported":
        reason = f"导出到 {p.get('path')}"
    elif event.type == "sandbox_executed":
        decision = f"exit_code={p.get('exit_code')}"
        reason = f"输入 {p.get('inputs')}｜命令 {' '.join(p.get('command', []))}"
    elif event.type == "subagent_started":
        reason = f"子会话 {p.get('child_session_id')}：{p.get('task', '')[:200]}"
    return {
        "ts": event.ts,
        "session_id": event.session_id,
        "parent_session_id": event.parent_session_id,
        "seq": event.seq,
        "tool_call_id": p.get("tool_call_id"),
        "actor": actor,
        "event": event.type,
        "tool": p.get("tool") or IMPLIED_TOOL.get(event.type),
        "decision": decision,
        "reason": reason,
        "sql_rendered": p.get("sql"),
        "sql_params": json.dumps(p["params"], ensure_ascii=False, default=str)
        if "params" in p
        else None,
        "snapshot_sha": p.get("snapshot_sha"),
        "artifact_ids": json.dumps(p["artifact_ids"]) if p.get("artifact_ids") else None,
        "approver": p.get("approver"),
    }


class AuditLog:
    """合规相关事件写 SQLite audit_log 表（与会话同库），字段见 docs/architecture.md §5.10。

    只插入、不更新不删除。写入失败时抛异常，不静默继续：工具内的写入失败会让这次调用按工具错误返回。
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with connect(db_path) as con:
            con.executescript(AUDIT_SCHEMA)

    def emit(self, event: Event) -> None:
        if event.type not in AUDIT_EVENT_TYPES:
            return
        row = audit_row(event)
        placeholders = ", ".join("?" for _ in AUDIT_COLUMNS)
        with connect(self.db_path) as con:
            con.execute(
                f"INSERT INTO audit_log ({', '.join(AUDIT_COLUMNS)}) VALUES ({placeholders})",
                [row[name] for name in AUDIT_COLUMNS],
            )

    def rows(self, session_id: str) -> list[dict[str, Any]]:
        """一个会话及其子会话的全部审计记录，按写入顺序。"""
        with connect(self.db_path) as con:
            cursor = con.execute(
                f"SELECT {', '.join(AUDIT_COLUMNS)} FROM audit_log "
                "WHERE session_id = ? OR parent_session_id = ? ORDER BY id",
                (session_id, session_id),
            )
            return [dict(zip(AUDIT_COLUMNS, record, strict=True)) for record in cursor]


class FanOut:
    """把同一个事件依次交给多个 sink（trace + 审计）。"""

    def __init__(self, *sinks: EventSink) -> None:
        self.sinks = sinks

    def emit(self, event: Event) -> None:
        for sink in self.sinks:
            sink.emit(event)
