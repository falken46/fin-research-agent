"""在发出请求前核对可用预算。服务端实际用量仍然独立入账。"""

from __future__ import annotations

from time import monotonic
from typing import TYPE_CHECKING

from harness.budget_probe import remaining
from harness.context import estimate_tokens
from harness.events import emit

if TYPE_CHECKING:
    from harness.events import EventSink
    from harness.family_store import FamilyStore
    from harness.session import Session

MIN_REPLY = 128
TARGET_REPLY = 512
MAX_REPLY = 8192  # 会话总额可能远高于单次输出需要
SIBLING_WAIT_SECONDS = 2.0


def request_limit(
    session: Session,
    prefix_chars: int,
    family: FamilyStore | None,
    events: EventSink | None,
    *,
    view_tokens: int | None = None,
    wait_for_sibling: bool = False,
) -> int:
    """先留输入、误差与最短有效回答。不足时可显式短等一次，再按实账转额。"""
    prompt = estimate_tokens(session, prefix_chars) if view_tokens is None else view_tokens
    margin = max(64, (prompt + 9) // 10)
    left, tools = remaining(session)
    limit = left - prompt - margin
    if limit < MIN_REPLY and family is not None:
        minimum = MIN_REPLY - limit
        outcome = None
        if wait_for_sibling is True:
            started = monotonic()
            outcome = family.wait_for_settlement(session, minimum, SIBLING_WAIT_SECONDS)
            wait_ms = int((monotonic() - started) * 1000)
        gained = family.extend(session, minimum, TARGET_REPLY - limit)
        if outcome:
            emit(
                events,
                session,
                "budget_action",
                action="sibling_wait",
                outcome=outcome,
                wait_ms=wait_ms,
                minimum=minimum,
                remaining=left,
                gained=gained,
            )
        if gained:
            left, tools = remaining(session)
            limit = left - prompt - margin
            emit(
                events,
                session,
                "budget_action",
                action="transfer",
                tokens=gained,
                quota=session.budget.max_session_tokens,
            )
    if limit < MIN_REPLY:
        emit(
            events,
            session,
            "budget_action",
            action="stop_before_request",
            prompt=prompt,
            margin=margin,
            remaining=left,
            minimum_output=MIN_REPLY,
        )
        return 0
    if session.parent_id and tools > 0 and session.turn < session.budget.max_turns:
        # 能负担两轮时，保留下轮输入、工具增量与收尾输出。当前输出还会成为下轮输入。
        closing = prompt + margin + 256 + TARGET_REPLY
        two_turn_limit = (limit - closing) // 2
        if two_turn_limit >= TARGET_REPLY:
            limit = two_turn_limit
        # 仅能支付当前轮时，不挤掉本轮完整作答的空间。下轮仍需按实际余额重新估计。
    return min(limit, MAX_REPLY)
