"""单步模型输入与请求身份。仅影响当前请求，不改写会话或自行调用工具。"""

from __future__ import annotations

import json
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from harness.contracts import ModelReply


@dataclass(frozen=True)
class RequestIdentity:
    session_id: str
    turn: int
    seq: int


active_request: ContextVar[RequestIdentity | None] = ContextVar("active_request", default=None)


@contextmanager
def request_scope(identity: RequestIdentity):
    token = active_request.set(identity)
    try:
        yield
    finally:
        active_request.reset(token)


class InvalidStep(ValueError):
    """已有单步约束，但当前证据不足以安全地生成下一次请求。"""


def _unique(items):
    if len(dict(items)) != len(items):
        raise ValueError("重复参数")
    return dict(items)


@dataclass(frozen=True)
class StepRequest:
    instruction: str
    tool: str
    arguments: dict

    def can_reissue(self, reply: ModelReply) -> bool:
        """只允许一次完整重提。原轮的所有工具均不得执行。"""
        if self.tool != "query_financials" or reply.finish_reason != "tool_calls":
            return False
        calls = reply.tool_calls
        if (
            len(calls) != 2
            or {c.name for c in calls} != {"load_skill", self.tool}
            or not all(c.id for c in calls)
            or calls[0].id == calls[1].id
        ):
            return False
        return self.matches(
            replace(reply, tool_calls=tuple(c for c in calls if c.name == self.tool))
        )

    def matches(self, reply: ModelReply) -> bool:
        if len(reply.tool_calls) != 1 or reply.tool_calls[0].name != self.tool:
            return False
        try:
            received = json.loads(reply.tool_calls[0].arguments, object_pairs_hook=_unique)
            return json.dumps(received, sort_keys=True, allow_nan=False) == json.dumps(
                self.arguments, sort_keys=True, allow_nan=False
            )
        except (TypeError, ValueError, RecursionError):
            return False
