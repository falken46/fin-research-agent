"""每次 Agent.run 独享决策状态。仅显式启用的评测使用，决策不接触判分。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from harness.artifacts import offload_if_large
from harness.budget_probe import remaining
from harness.context import estimate_tokens, validate_messages
from harness.contracts import ToolCall, ToolResult
from harness.dispatcher import Dispatcher
from harness.events import EventSink, emit
from harness.session import Session


@dataclass(frozen=True)
class BudgetPolicy:
    arm: str
    submit: str
    sandbox: str
    output: int = 1024
    close: int = 512
    parent_reserve: int = 9000

    def __post_init__(self):
        if (
            self.arm not in ("A", "B", "C", "D")
            or min(self.output, self.close, self.parent_reserve) < 0
        ):
            raise ValueError("invalid budget policy")

    @property
    def active(self):
        return self.arm in ("C", "D")


def signature(call: ToolCall) -> str:
    try:
        return json.dumps(json.loads(call.arguments), sort_keys=True, ensure_ascii=False)
    except ValueError:
        return call.arguments


@dataclass
class Control:
    policy: BudgetPolicy
    events: EventSink | None
    submitted: bool = False
    limited: bool = False
    retry: bool = False
    blocked: set[str] = field(default_factory=set)

    def balance(self, s: Session) -> tuple[int, int]:
        left, calls = remaining(s)
        if s.parent_id:
            left -= self.policy.parent_reserve
            calls -= 1
        return left, calls

    def skip_summary(self, s: Session, prefix: int) -> bool:
        if not self.policy.active:
            return False
        from harness.context import (
            SUMMARIZER_SYSTEM,
            TOKENS_PER_CHAR,
            TRIGGER_RATIO,
            find_cut,
            message_chars,
            transcript,
        )

        before = estimate_tokens(s, prefix)
        if before <= s.budget.context_budget_tokens * TRIGGER_RATIO:
            return False
        cut = find_cut(s.messages)
        if cut is None:
            return False
        messages = [{"role": "user", "content": transcript(s.messages[:cut])}]
        summary = int((len(SUMMARIZER_SYSTEM) + message_chars(messages)) * TOKENS_PER_CHAR)
        if summary + self.policy.output + before + self.policy.close > self.balance(s)[0]:
            emit(
                self.events,
                s,
                "budget_action",
                action="skip_summary",
                prompt=before,
                summary_prompt=summary,
            )
            return True
        return False

    def shrink(self, s: Session, dispatcher: Dispatcher) -> bool:
        # 保留原件和调用 ID。只改已外置表的预览，或无损外置未外置的大表。
        changed = []
        for i, m in enumerate(s.messages):
            if m["role"] != "tool":
                continue
            body = json.loads(m["content"])
            summary = body.get("summary") or {}
            key = body.get("artifact_id")
            if key and summary.get("preview"):
                summary.pop("preview")
                body["summary"] = summary
                text = json.dumps(body, ensure_ascii=False)
            elif (body.get("data") or {}).get("rows") and dispatcher.artifacts and not key:
                if "total" in body["data"]:  # 用户明确请求的回读页
                    continue
                try:
                    short, key = offload_if_large(
                        dispatcher.artifacts, s.id, "budget", ToolResult.success(body["data"])
                    )
                except Exception as exc:
                    emit(
                        self.events,
                        s,
                        "budget_action",
                        action="offload_error",
                        error=type(exc).__name__,
                    )
                    return False
                if not key:
                    continue
                text = short.to_content()
            else:
                continue
            if len(text) < len(m["content"]):
                changed.append((i, dict(m, content=text), key))
        if changed:
            view = list(s.messages)
            for i, m, _ in changed:
                view[i] = m
            if validate_messages(view):
                return False
            s.messages[:] = view
            s.context_baseline = None
            emit(
                self.events,
                s,
                "budget_action",
                action="shrink",
                artifacts=[(m["tool_call_id"], k) for _, m, k in changed],
            )
        return True

    def remind(self, s: Session, turns: int) -> None:
        message = (
            f"<budget>剩余 {remaining(s)[0]} token（含后续输入和输出）、"
            f"{remaining(s)[1]} 次工具、{turns} 轮。请为收尾保留空间。"
            "证据不足请说明缺口，禁止猜测。</budget>"
        )
        s.append_user(message)

    def prepare(self, s: Session, prefix: int, dispatcher: Dispatcher) -> bool:
        cfg = self.policy
        if cfg.arm == "A":
            return True
        left, calls = self.balance(s)
        turns = s.budget.max_turns - s.turn + 1
        self.remind(s, turns)
        if not cfg.active:
            return True
        prompt = estimate_tokens(s, prefix)
        need_submit = not s.parent_id and not self.submitted

        # 本轮 + 必需的下一轮回复。允许探索时还要容纳一个额外请求。
        def required(size):
            return size * 2 + 2 * cfg.output + cfg.close if need_submit else size + cfg.close

        if required(prompt) > left:
            if not self.shrink(s, dispatcher):
                return False
            prompt = estimate_tokens(s, prefix)
        can_explore = (
            left >= required(prompt) + prompt + cfg.output
            and turns > 1 + int(need_submit)
            and calls > int(need_submit)
        )
        self.limited = self.limited or self.submitted or not can_explore
        note = ""
        if self.retry and cfg.arm == "D":
            # 给重试的结果回传额外留出空间，不能只看下一次模型请求。
            can_explore = can_explore and left >= required(prompt) + prompt + 2 * cfg.output
            self.limited = self.limited or not can_explore
            note = "上次计算超时。不可原样重放不可重试的调用。只有改进方案且预算充足才可重试。"
            emit(self.events, s, "budget_action", action="review_retry", fits=can_explore)
        self.retry = False
        if self.limited:
            note += (
                "停止探索。如未提交，请仅用已有证据提交一次，证据不足提交 unable。"
                if need_submit
                else "停止调用工具，依据现有证据给出简短最终回复。"
            )
        if note:
            s.messages[-1]["content"] += note
        prompt = estimate_tokens(s, prefix)
        fits = left >= prompt + cfg.close and (not need_submit or (turns >= 2 and calls >= 1))
        # 临界区允许短提交，但必须同时留下最终轮输入与两个短输出。
        if need_submit and left < 2 * prompt + 3 * cfg.close:
            fits = False
        action = ("final_only" if self.limited else "continue") if fits else "stop"
        emit(
            self.events,
            s,
            "budget_action",
            action=action,
            left=left,
            prompt=prompt,
            planned=required(prompt),
            calls=calls,
            turns=turns,
        )
        return fits

    def refusal(self, s: Session, call: ToolCall) -> str | None:
        cfg = self.policy
        if s.parent_id and call.name == cfg.submit:
            return "子任务只能向主会话返回证据"
        if not cfg.active:
            return None
        left, calls = self.balance(s)
        submit = call.name == cfg.submit and not s.parent_id
        if calls <= 0 or left <= 0:
            return "预算已耗尽"
        if self.submitted or (self.limited and not submit):
            return "已进入收尾阶段"
        if not submit and not s.parent_id and calls <= 1:
            return "保留提交次数"
        if cfg.arm == "D" and call.name == cfg.sandbox and signature(call) in self.blocked:
            return "不可原样重试上次超时计算"
        return None

    def observe(self, call: ToolCall, result: ToolResult) -> None:
        if call.name == self.policy.submit and result.ok:
            self.submitted = True
        if (
            self.policy.arm == "D"
            and call.name == self.policy.sandbox
            and result.error
            and result.error.code == "timeout"
        ):
            self.retry = True
            if not result.error.retryable:
                self.blocked.add(signature(call))
