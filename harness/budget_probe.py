"""可选预算观测。只追加 trace，不改请求、用量、工具执行与终止条件。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from harness.events import EventSink, emit

if TYPE_CHECKING:
    from harness.contracts import Usage
    from harness.session import Session


def remaining(session: Session) -> tuple[int, int]:
    budget = session.budget
    tokens = budget.max_session_tokens - budget.used_tokens
    calls = budget.max_tool_calls - budget.used_tool_calls
    while budget.parent:
        budget = budget.parent
        tokens = min(tokens, budget.max_session_tokens - budget.used_tokens)
        calls = min(calls, budget.max_tool_calls - budget.used_tool_calls)
    return tokens, calls


def closing_estimate(previous_total: int, margin: int) -> int:
    return previous_total + margin


@dataclass(frozen=True)
class Forecast:
    request_id: str
    left: int
    prompt: int
    estimate: int

    def finish(self, sink: EventSink | None, session: Session, usage: Usage | None) -> None:
        if usage and not usage.prompt_tokens and not usage.completion_tokens:
            usage = None  # 兼容接入层在接口未返回 usage 时填充的占位值
        actual = usage.prompt_tokens + usage.completion_tokens if usage else None
        emit(
            sink,
            session,
            "budget_actual",
            request_id=self.request_id,
            prompt=usage.prompt_tokens if usage else None,
            output=usage.completion_tokens if usage else None,
            prompt_error=usage.prompt_tokens - self.prompt if usage else None,
            total_error=actual - self.estimate if actual is not None else None,
            over_by=max(0, actual - self.left) if actual is not None else None,
        )


@dataclass(frozen=True)
class BudgetProbe:
    output_reserve: int = 4096
    closing_tool: str | None = None
    closing_margin: int | None = None

    def __post_init__(self) -> None:
        if self.output_reserve < 0 or (self.closing_margin is not None and self.closing_margin < 0):
            raise ValueError("negative reserve")

    def start(
        self,
        sink: EventSink | None,
        session: Session,
        kind: str,
        prompt: int,
        closing_base: int | None = None,
        timeout: bool = False,
    ) -> Forecast:
        left, calls = remaining(session)
        turns = session.budget.max_turns - session.turn + 1
        request_id = f"{session.id}:{session.turn}:{kind}"
        if closing_base and self.closing_margin is not None:
            estimate = closing_estimate(closing_base, self.closing_margin)
            method = "previous_total_plus_margin"
        else:
            estimate = prompt + self.output_reserve
            method = "input_plus_reserve"
        if left <= 0:
            action, reason = "stop", "tokens_exhausted"
        elif estimate > left:
            action, reason = "shrink", "next_request"
        elif kind == "closing" or turns <= 1 or calls <= 0:
            action, reason = "final_only", "submitted" if kind == "closing" else "limit"
        elif timeout and 2 * estimate > left:
            action, reason = "review_retry", "retry_and_close"
        else:
            action, reason = "continue", "fits"
        emit(
            sink,
            session,
            "budget_forecast",
            request_id=request_id,
            kind=kind,
            remaining_tokens=left,
            calls_left=calls,
            turns_left=turns,
            prompt=prompt,
            estimate=estimate,
            method=method,
            closing_base=closing_base,
            closing_margin=self.closing_margin,
            output_reserve=self.output_reserve,
            timeout=timeout,
            action=action,
            reason=reason,
        )
        return Forecast(request_id, left, prompt, estimate)
