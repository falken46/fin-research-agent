"""会话状态与持久化。docs/architecture.md §5.9。

迁移状态：mini-claude-code 的对话历史是 cli.py 里的一个内存列表，待办列表是
harness/planning.py 的模块级全局变量（主 Agent 与子 Agent 会共享）。
现在会话状态集中到 Session，并落 SQLite。
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from harness.checkpoint import (
    VERSION,
    BudgetState,
    Checkpoint,
    CheckpointError,
    CheckpointV1,
    SessionHistory,
    checksum,
)
from harness.contracts import ModelReply, ToolResult, Usage
from harness.db import connect
from harness.execution import Execution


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

    @classmethod
    def from_state(cls, state: BudgetState) -> Budget:
        parent = cls.from_state(state.parent) if state.parent is not None else None
        return cls(**state.model_dump(exclude={"parent"}), parent=parent)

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
    status: str = "running"
    stop_reason: str | None = None
    execution: Execution | None = None
    compacted_question: str | None = None  # 首次压缩前的原题，仅用于本地核对交付约束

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
CREATE TABLE IF NOT EXISTS session_checkpoints (
    session_id TEXT PRIMARY KEY REFERENCES sessions(id),
    version INTEGER NOT NULL, payload TEXT NOT NULL, checksum TEXT NOT NULL
);
"""
INSERT_SESSION = """
INSERT INTO sessions (id, parent_id, profile, snapshot_sha, prompt_version, plan, enabled_tools,
                      turn, usage, status, stop_reason, created_at, updated_at)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""
UPSERT_SESSION = (
    INSERT_SESSION
    + """
ON CONFLICT(id) DO UPDATE SET
    parent_id = excluded.parent_id, profile = excluded.profile,
    snapshot_sha = excluded.snapshot_sha,
    prompt_version = excluded.prompt_version, plan = excluded.plan,
    enabled_tools = excluded.enabled_tools,
    turn = excluded.turn, usage = excluded.usage, status = excluded.status,
    stop_reason = excluded.stop_reason, updated_at = excluded.updated_at
"""
)


class SessionStore:
    """会话状态与消息在同一事务提交。旧会话可用 history 查看，不能直接 load。"""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with connect(self.db_path) as con:
            con.executescript(SCHEMA)

    @contextmanager
    def exclusive(self, session_id: str):
        """跨进程独占，锁住读到执行结束的整个区间，不锁主库或其他会话。

        只借用独立 SQLite 文件的写锁，不改业务数据。进程退出后锁自动释放。
        """
        db = self.db_path.resolve()
        locks = db.with_name(db.name + ".locks")
        locks.mkdir(exist_ok=True)
        key = hashlib.sha256(session_id.encode()).hexdigest()
        with closing(sqlite3.connect(locks / key, timeout=0)) as guard:
            try:
                guard.execute("BEGIN IMMEDIATE")
            except sqlite3.OperationalError as exc:
                raise CheckpointError("会话已占用或无法加锁") from exc
            yield

    def save(
        self,
        session: Session,
        status: str | None = None,
        stop_reason: str | None = None,
        *,
        create_only: bool = False,
        parent: Session | None = None,
    ) -> None:
        if status is None:
            status = session.status
            if stop_reason is None:
                stop_reason = session.stop_reason
        # 两行快照和各自消息在同一写事务内。提交失败不发布新的父会话用量。
        with connect(self.db_path) as con:
            digest = self._write(con, session, status, stop_reason, create_only)
            if parent is not None:
                from harness.linked import joined

                paired = joined(parent, session, digest, first=create_only)
                self._write(con, paired, paired.status, paired.stop_reason, False)
        session.status, session.stop_reason = status, stop_reason
        if parent is not None:
            parent.execution, parent.usage = paired.execution, paired.usage

    @staticmethod
    def _write(
        con: sqlite3.Connection,
        session: Session,
        status: str,
        stop_reason: str | None,
        create_only: bool,
    ) -> str:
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
        )
        messages = [
            (session.id, i, json.dumps(m, ensure_ascii=False))
            for i, m in enumerate(session.messages)
        ]
        # 原 approvals 表按调用保存最后一次决定。完整审批顺序在检查点里。
        latest = {a["tool_call_id"]: a for a in session.approvals}
        approvals = [
            (session.id, a["tool_call_id"], a["tool"], int(a["approved"]), a["approver"],
             a["note"], a["reason"])
            for a in latest.values()
        ]  # fmt: skip
        if session.execution is not None:
            session.execution.check_session(session.turn, session.messages, status, stop_reason)
        payload = Checkpoint.model_validate(session).model_dump_json()
        digest = checksum(row, messages, approvals, payload)
        # 首次启动只允许 INSERT，避免同名新对象覆盖已中断或已结束的会话。
        statement = INSERT_SESSION if create_only else UPSERT_SESSION
        con.execute(statement, (*row, now, now))
        con.execute("DELETE FROM messages WHERE session_id = ?", (session.id,))
        con.executemany("INSERT INTO messages VALUES (?, ?, ?)", messages)
        con.execute("DELETE FROM approvals WHERE session_id = ?", (session.id,))
        con.executemany("INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?)", approvals)
        con.execute(
            "INSERT OR REPLACE INTO session_checkpoints "
            "(session_id, version, payload, checksum) VALUES (?, ?, ?, ?)",
            (session.id, VERSION, payload, digest),
        )
        return digest

    def history(self, session_id: str) -> SessionHistory:
        """只取历史信息，旧版记录没有可验证的剩余额度。"""
        history, _ = self._read(session_id)
        return history

    def load(
        self, session_id: str, *, parent: Session | None = None, expected_digest: str | None = None
    ) -> Session:
        """还原显式保存的状态。可核对并接入同一时刻的父会话，共享后续扣账。"""
        link = parent.execution.child if parent and parent.execution else None
        if link and link.child_id != session_id:
            raise CheckpointError("当前等待的是另一子会话")
        history, state = self._read(session_id, link.child_digest if link else expected_digest)
        if state is None:
            raise CheckpointError("缺少预算检查点，请用 history 查看历史，不能直接恢复")
        budget = Budget.from_state(state.budget)
        if parent is not None:
            if (
                parent.id != history.parent_id
                or budget.parent is None
                or asdict(parent.budget) != asdict(budget.parent)
            ):
                raise CheckpointError("父会话或预算与保存时不一致，请先核对")
            budget.parent = parent.budget
        fields = vars(history) | state.model_dump(exclude={"budget", "execution"})
        result = Session(**fields, budget=budget, execution=state.execution)
        if link:
            from harness.linked import validate

            validate(parent, result)
        return result

    def _read(
        self, session_id: str, expected_digest: str | None = None
    ) -> tuple[SessionHistory, Checkpoint | None]:
        with connect(self.db_path) as con:
            # sqlite3 默认不会为 SELECT 开启事务，多次查询需要固定在同一快照。
            con.execute("BEGIN")
            header = con.cursor()
            header.row_factory = sqlite3.Row
            row = header.execute(
                "SELECT id, parent_id, profile, snapshot_sha, prompt_version, plan, "
                "enabled_tools, turn, usage, status, stop_reason FROM sessions WHERE id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                raise KeyError(f"会话不存在：{session_id}")
            messages = con.execute(
                "SELECT session_id, seq, message FROM messages WHERE session_id = ? ORDER BY seq",
                (session_id,),
            ).fetchall()
            approvals = con.execute(
                "SELECT session_id, tool_call_id, tool, approved, approver, note, reason "
                "FROM approvals WHERE session_id = ? ORDER BY rowid",
                (session_id,),
            ).fetchall()
            record = con.execute(
                "SELECT version, payload, checksum FROM session_checkpoints WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        state = None
        if record is not None:
            version, payload, digest = record
            if expected_digest is not None and expected_digest != digest:
                raise CheckpointError("子会话版本与父会话记录不匹配")
            if version not in (1, VERSION):
                raise CheckpointError(f"不支持的检查点版本 {version}")
            if digest != checksum(tuple(row), messages, approvals, payload, version=version):
                raise CheckpointError("检查点与会话数据校验不一致，不能恢复")
            try:
                if version == 1:
                    old = CheckpointV1.model_validate_json(payload)
                    state = Checkpoint(
                        **old.model_dump(),
                        execution=Execution(phase="untracked", turn=row["turn"]),
                    )
                else:
                    state = Checkpoint.model_validate_json(payload)
            except ValueError as exc:
                raise CheckpointError("检查点字段不完整或类型错误") from exc
        history = SessionHistory(
            id=row["id"],
            parent_id=row["parent_id"],
            profile=row["profile"],
            snapshot_sha=row["snapshot_sha"] or "",
            prompt_version=row["prompt_version"] or "",
            plan=json.loads(row["plan"]),
            enabled_tools=frozenset(json.loads(row["enabled_tools"])),
            turn=row["turn"],
            usage=Usage(**json.loads(row["usage"])),
            status=row["status"],
            stop_reason=row["stop_reason"],
            messages=[json.loads(m) for _, _, m in messages],
            approvals=state.approvals
            if state is not None
            else [
                {
                    "tool_call_id": call_id,
                    "tool": tool,
                    "approved": bool(approved),
                    "approver": approver,
                    "note": note,
                    "reason": reason,
                }
                for _, call_id, tool, approved, approver, note, reason in approvals
            ],
        )
        if state is not None and state.execution is not None:
            try:
                state.execution.check_session(
                    history.turn, history.messages, history.status, history.stop_reason
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise CheckpointError("检查点的执行位置与会话不一致") from exc
        return history, state
