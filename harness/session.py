"""会话状态与持久化。docs/architecture.md §5.9。

迁移状态：mini-claude-code 的对话历史是 cli.py 里的一个内存列表，待办列表是
harness/planning.py 的模块级全局变量（主 Agent 与子 Agent 会共享）。
现在会话状态集中到 Session，并落 SQLite。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.contracts import ModelReply, ToolResult, Usage
from harness.db import connect


@dataclass
class Budget:
    """预算上限。used_* 只通过 charge 累加；子会话的预算挂在主会话预算下，用量同时计入两边。

    context_budget_tokens 不是停止条件：单次请求的上下文估算超过它的 70% 时压缩历史（context.py）。
    """

    max_turns: int = 15
    max_tool_calls: int = 30
    max_session_tokens: int = 200_000
    context_budget_tokens: int = 32_000
    used_tool_calls: int = 0
    used_tokens: int = 0
    parent: Budget | None = field(default=None, repr=False, compare=False)

    def charge(self, *, tokens: int = 0, tool_calls: int = 0) -> None:
        self.used_tokens += tokens
        self.used_tool_calls += tool_calls
        if self.parent is not None:
            self.parent.charge(tokens=tokens, tool_calls=tool_calls)

    def exceeded(self) -> bool:
        """自身或主会话预算任一用完即为超限：主会话预算耗尽时子会话同时停止。"""
        own = (
            self.used_tool_calls >= self.max_tool_calls
            or self.used_tokens >= self.max_session_tokens
        )
        return own or (self.parent is not None and self.parent.exceeded())


@dataclass
class Session:
    """一次会话的全部可变状态。消息采用 OpenAI chat 格式。"""

    id: str
    profile: str
    parent_id: str | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    plan: list[dict[str, str]] = field(default_factory=list)
    enabled_tools: frozenset[str] = frozenset()
    budget: Budget = field(default_factory=Budget)
    snapshot_sha: str = ""
    prompt_version: str = ""
    turn: int = 0
    event_seq: int = 0
    usage: Usage = field(default_factory=Usage)
    invalid_streaks: dict[str, int] = field(default_factory=dict)  # 每个工具连续参数错误次数
    rounds_since_plan_update: int = 0
    output_revisions: int = 0  # 回答发出前检查要求改写的次数
    approvals: list[dict[str, Any]] = field(default_factory=list)  # 人工批准记录
    # 上一次请求的 (usage.prompt_tokens, 当时发送的消息条数)，token 估算的基准；压缩后清空
    context_baseline: tuple[int, int] | None = None
    compactions: int = 0
    subagents_spawned: int = 0

    def next_seq(self) -> int:
        self.event_seq += 1
        return self.event_seq

    def append_user(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def append_assistant(self, reply: ModelReply) -> None:
        """带 tool_calls 时 content 可以为空；每个调用之后都必须有对应的 tool 消息。

        思考内容随消息保留：请求带工具时，历史里的 reasoning_content 缺失会导致接口返回 400。
        """
        message: dict[str, Any] = {"role": "assistant", "content": reply.text}
        if reply.reasoning:
            message["reasoning_content"] = reply.reasoning
        if reply.tool_calls:
            message["content"] = reply.text or None
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                }
                for call in reply.tool_calls
            ]
        self.messages.append(message)

    def append_tool(self, tool_call_id: str, result: ToolResult) -> None:
        self.messages.append(
            {"role": "tool", "tool_call_id": tool_call_id, "content": result.to_content()}
        )


SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY, parent_id TEXT, profile TEXT NOT NULL,
    snapshot_sha TEXT, prompt_version TEXT, plan TEXT NOT NULL, enabled_tools TEXT NOT NULL,
    turn INTEGER NOT NULL, usage TEXT NOT NULL, status TEXT NOT NULL, stop_reason TEXT,
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    session_id TEXT NOT NULL, seq INTEGER NOT NULL, message TEXT NOT NULL,
    PRIMARY KEY (session_id, seq)
);
CREATE TABLE IF NOT EXISTS approvals (
    session_id TEXT NOT NULL, tool_call_id TEXT NOT NULL, tool TEXT NOT NULL,
    approved INTEGER NOT NULL, approver TEXT NOT NULL, note TEXT, reason TEXT,
    PRIMARY KEY (session_id, tool_call_id)
);
"""
UPSERT_SESSION = """
INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(id) DO UPDATE SET plan = excluded.plan, turn = excluded.turn,
    usage = excluded.usage, status = excluded.status, stop_reason = excluded.stop_reason,
    updated_at = excluded.updated_at
"""


class SessionStore:
    """SQLite runtime/sessions.db。

    保存会话、消息与人工批准记录；合规相关事件另写 audit_log（harness/events.py 的 AuditLog）。
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self.db_path) as con:
            con.executescript(SCHEMA)

    def save(self, session: Session, status: str = "running", stop_reason: str | None = None):
        now = datetime.now(UTC).isoformat()
        row = (
            session.id,
            session.parent_id,
            session.profile,
            session.snapshot_sha,
            session.prompt_version,
            json.dumps(session.plan, ensure_ascii=False),
            json.dumps(sorted(session.enabled_tools)),
            session.turn,
            json.dumps(asdict(session.usage)),
            status,
            stop_reason,
            now,
            now,
        )
        messages = [
            (session.id, i, json.dumps(m, ensure_ascii=False))
            for i, m in enumerate(session.messages)
        ]
        approvals = [
            (session.id, a["tool_call_id"], a["tool"], int(a["approved"]), a["approver"],
             a["note"], a["reason"])
            for a in session.approvals
        ]  # fmt: skip
        with connect(self.db_path) as con:
            con.execute(UPSERT_SESSION, row)
            con.execute("DELETE FROM messages WHERE session_id = ?", (session.id,))
            con.executemany("INSERT INTO messages VALUES (?, ?, ?)", messages)
            con.executemany(
                "INSERT OR REPLACE INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?)", approvals
            )

    def load(self, session_id: str) -> Session:
        """还原消息、计划与配置；预算用量不还原（跨进程恢复尚未实现）。"""
        with connect(self.db_path) as con:
            row = con.execute(
                "SELECT parent_id, profile, snapshot_sha, prompt_version, plan, enabled_tools, "
                "turn, usage FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"会话不存在：{session_id}")
            stored = con.execute(
                "SELECT message FROM messages WHERE session_id = ? ORDER BY seq", (session_id,)
            ).fetchall()
            approvals = [
                {"tool_call_id": r[0], "tool": r[1], "approved": bool(r[2]), "approver": r[3],
                 "note": r[4], "reason": r[5]}
                for r in con.execute(
                    "SELECT tool_call_id, tool, approved, approver, note, reason FROM approvals "
                    "WHERE session_id = ? ORDER BY rowid", (session_id,))
            ]  # fmt: skip
        parent_id, profile, snapshot_sha, prompt_version, plan, tools, turn, usage = row
        return Session(
            id=session_id,
            parent_id=parent_id,
            profile=profile,
            messages=[json.loads(m) for (m,) in stored],
            plan=json.loads(plan),
            enabled_tools=frozenset(json.loads(tools)),
            snapshot_sha=snapshot_sha or "",
            prompt_version=prompt_version or "",
            turn=turn,
            usage=Usage(**json.loads(usage)),
            approvals=approvals,
        )
