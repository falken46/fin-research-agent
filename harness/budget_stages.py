"""E3.1 v2 分阶段预估。每次运行独立校准，输入只来自当前会话。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from math import isfinite

from harness.budget_policy import BudgetPolicy, Control
from harness.context import TOKENS_PER_CHAR, estimate_tokens, message_chars
from harness.dispatcher import Dispatcher
from harness.events import emit
from harness.session import Session


@dataclass(frozen=True)
class StagedPolicy(BudgetPolicy):
    # 根据上轮开发集选择较保守的扣减量。历史增加仍用 context 的估值。
    schema_rate: float = 0.35
    tool_growth: int = 512
    submit_growth: int = 256
    retry_extra: int = 1024

    def __post_init__(self):
        super().__post_init__()
        if (
            not self.active
            or not isfinite(self.schema_rate)
            or not 0 < self.schema_rate <= TOKENS_PER_CHAR
            or min(self.tool_growth, self.submit_growth, self.retry_extra) < 0
        ):
            raise ValueError("invalid staged policy")


def schema_chars(tools: list[dict]) -> int:
    return len(json.dumps(tools, ensure_ascii=False)) if tools else 0


@dataclass(frozen=True)
class Inputs:
    explore: int
    submit: int
    reply: int


@dataclass(frozen=True)
class Plan:
    """再探索一次的三段费用。planned 和 minimum 则是在本轮直接收尾的门槛。"""

    explore_cost: int
    submit_cost: int
    reply_cost: int
    retry_extra: int
    threshold: int
    planned: int
    minimum: int


def project(cfg: StagedPolicy, p: Inputs, *, need_submit: bool, retry: bool) -> Plan:
    # 新的调用与结果会出现在提交和回复两次输入中。提交回执只出现在回复中。
    retry_extra = cfg.retry_extra if retry and cfg.arm == "D" else 0
    explore = p.explore + cfg.output + retry_extra
    if need_submit:
        submit = p.submit + cfg.output + cfg.tool_growth
        reply = p.reply + cfg.output + cfg.tool_growth + cfg.submit_growth + cfg.close
        base = p.submit + p.reply + cfg.submit_growth
        planned = base + 2 * cfg.output + cfg.close
        minimum = base + 3 * cfg.close
    else:
        # 子任务只需向父会话交付一次结果。已提交的主会话也只需回复。
        submit = 0
        reply = p.reply + cfg.tool_growth + cfg.close
        planned = minimum = p.reply + cfg.close
    return Plan(explore, submit, reply, retry_extra, explore + submit + reply, planned, minimum)


@dataclass(kw_only=True)
class StagedControl(Control):
    policy: StagedPolicy
    tools: list[dict]
    last_chars: int | None = None
    prompt: int = 0

    def __post_init__(self):
        self.full = schema_chars(self.tools)
        self.only_submit = schema_chars(
            [t for t in self.tools if t["function"]["name"] == self.policy.submit]
        )

    def record_prefix(self, sent_tools: list[dict]) -> None:
        # 仅在 loop 更新了实际 prompt_tokens 的基线时同步。模型可能在全工具轮自行提交。
        self.last_chars = schema_chars(sent_tools)

    @property
    def exploration_tools(self) -> list[dict]:
        return self.tools

    def inputs(self, s: Session, prefix: int) -> Inputs:
        base = s.context_baseline
        warm = base is not None and base[1] <= len(s.messages) and self.last_chars is not None
        current = estimate_tokens(s, prefix) if warm else message_chars(s.messages)

        def estimate(target: int) -> int:
            if warm:
                # estimate_tokens 已包含上次实际发送的工具，只加差值。
                return max(1, current + int((target - self.last_chars) * self.policy.schema_rate))
            # 首轮、压缩或外置替换历史后，不得再从旧的实耗中扣减。
            return int((current + prefix - self.full + target) * TOKENS_PER_CHAR)

        return Inputs(
            estimate(schema_chars(self.exploration_tools)), estimate(self.only_submit), estimate(0)
        )

    def prepare(self, s: Session, prefix: int, dispatcher: Dispatcher) -> bool:
        left, calls = self.balance(s)
        turns = s.budget.max_turns - s.turn + 1
        need_submit = not s.parent_id and not self.submitted
        self.remind(s, turns)
        if self.retry:
            s.messages[-1]["content"] += (
                "上次计算超时。不可原样重放不可重试的调用。只有改进方案且预算充足才可重试。"
            )

        def estimate():
            p = self.inputs(s, prefix)
            return p, project(self.policy, p, need_submit=need_submit, retry=self.retry)

        p, plan = estimate()
        if plan.planned > left:
            if not self.shrink(s, dispatcher):
                return False
            p, plan = estimate()

        reason = "fits"
        if self.submitted or self.limited:
            reason = "submitted" if self.submitted else "already_limited"
        elif turns <= 1 + int(need_submit) or calls <= int(need_submit):
            reason = "turns_or_calls"
        elif left < plan.threshold:
            reason = "retry_margin" if left >= plan.threshold - plan.retry_extra else "tokens"

        self.limited = reason != "fits"
        if self.retry:
            emit(
                self.events,
                s,
                "budget_action",
                action="review_retry",
                fits=not self.limited,
                left=left,
                threshold=plan.threshold,
                retry_extra=plan.retry_extra,
            )
        self.retry = False
        stage = "explore"
        if self.limited:
            stage = "submit" if need_submit else "reply"
            s.messages[-1]["content"] += (
                "停止探索。如未提交，请仅用已有证据提交一次，证据不足提交 unable。"
                if need_submit
                else "停止调用工具，依据现有证据给出简短最终回复。"
            )
            # 探索门槛保留决策时的值，收尾门槛和观测使用发出前的最终消息。
            p, closing = estimate()
        else:
            closing = plan
        self.prompt = getattr(p, stage)
        fits = left >= closing.minimum and (not need_submit or (turns >= 2 and calls >= 1))
        if not fits:
            reason = "closing_tokens" if left < closing.minimum else "closing_turns_or_calls"
        emit(
            self.events,
            s,
            "budget_action",
            action=("final_only" if self.limited else "continue") if fits else "stop",
            reason=reason,
            stage=stage,
            left=left,
            calls=calls,
            turns=turns,
            prompt=self.prompt,
            inputs=asdict(p),
            **dict(asdict(plan), planned=closing.planned, minimum=closing.minimum),
        )
        return fits
