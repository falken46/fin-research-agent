"""主循环。docs/architecture.md §4.1。

迁移自 mini-claude-code 的 agent_loop，保留「模型要工具就执行、不要就结束」的骨架。改动：
- 结束条件从 Anthropic 的 stop_reason == "tool_use" 改为看回复里有没有 tool_calls（OpenAI 兼容）
- 工具执行交给 Dispatcher，错误以结构化结果回传，循环本身不处理工具细节
- 轮数、工具调用数、token 三种预算；停止原因分类，只有 completed 算成功
- system prompt 与工具列表在一次运行内固定不变，计划提醒追加在消息末尾，保持前缀稳定
- 回答发出前检查：可放行（可替换回答）、要求改写（每次运行最多一次）或拦下（output_blocked）
- 每次调用模型前交给 ContextManager 估算上下文，超阈值时压缩较早的历史
- 子 Agent 调用的也是本循环的 run（subagent.py），不另写循环
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass

from harness import planning
from harness.budget_policy import BudgetPolicy, Control
from harness.budget_probe import BudgetProbe, remaining
from harness.budget_stages import StagedControl, StagedPolicy
from harness.context import ContextManager, estimate_tokens
from harness.contracts import ModelReply, RunResult, StopReason, ToolResult
from harness.dispatcher import Dispatcher
from harness.events import EventSink, emit
from harness.hooks import HookOutcome, HookRegistry
from harness.model import ChatModel, ModelError
from harness.session import Session, SessionStore
from harness.tools import Registry
from harness.work_policy import WorkControl, WorkPolicy

MAX_OUTPUT_REVISIONS = 1  # 回答发出前检查最多要求改写一次，防止来回打转


@dataclass
class Agent:
    model: ChatModel
    registry: Registry
    dispatcher: Dispatcher
    system_prompt: str
    events: EventSink | None = None
    store: SessionStore | None = None
    hooks: HookRegistry | None = None
    context: ContextManager | None = None
    budget_probe: BudgetProbe | None = None
    budget_policy: BudgetPolicy | None = None

    def run(self, session: Session, user_input: str, *, pause_on_submit: bool = False) -> RunResult:
        session.append_user(user_input)
        tools = self.registry.schemas(session.enabled_tools)  # 一次运行内固定，保持前缀稳定
        emit(self.events, session, "session_start", profile=session.profile, question=user_input,
             tools=[t["function"]["name"] for t in tools], snapshot_sha=session.snapshot_sha,
             prompt_version=session.prompt_version)  # fmt: skip
        prefix_chars = len(self.system_prompt) + len(json.dumps(tools, ensure_ascii=False))

        probe = self.budget_probe
        control = None
        staged = None
        if isinstance(self.budget_policy, StagedPolicy):
            controller = (
                WorkControl if isinstance(self.budget_policy, WorkPolicy) else StagedControl
            )
            staged = controller(policy=self.budget_policy, events=self.events, tools=tools)
            control = staged
        elif self.budget_policy:
            control = Control(self.budget_policy, self.events)
        closing_base = None
        timeout = revising = False
        answer_only = False
        for _ in range(session.budget.max_turns):
            session.turn += 1
            compacted = False
            if self.context is not None and not (
                control and control.skip_summary(session, prefix_chars)
            ):
                compacted = self.context.prepare(session, prefix_chars, probe)
            if control and not control.prepare(session, prefix_chars, self.dispatcher):
                return self._finish(session, "budget_exceeded")
            available = staged.exploration_tools if staged else tools
            if control and control.limited:
                available = (
                    []
                    if control.submitted or session.parent_id
                    else [t for t in tools if t["function"]["name"] == control.policy.submit]
                )
            if answer_only:
                available = []
                if remaining(session)[0] < estimate_tokens(session, len(self.system_prompt)) + 512:
                    return self._finish(session, "budget_exceeded")
            forecast = None
            if probe:
                kind = "closing" if closing_base is not None else "agent"
                forecast = probe.start(
                    self.events,
                    session,
                    "revision" if revising else kind,
                    staged.prompt if staged else estimate_tokens(session, prefix_chars),
                    None if compacted or staged else closing_base,
                    timeout,
                )
                closing_base = None
                timeout = revising = False
            sent = len(session.messages)
            emit(self.events, session, "model_request", messages=sent)
            try:
                reply = self.model.complete(
                    system=self.system_prompt, messages=session.messages, tools=available
                )
            except ModelError as exc:
                if forecast:
                    forecast.finish(self.events, session, None)
                emit(self.events, session, "error", source="model", message=str(exc))
                return self._finish(session, "model_error")
            self._record(session, reply, sent)
            if staged and reply.usage.prompt_tokens > 0:
                staged.record_prefix(available)
            if forecast:
                forecast.finish(self.events, session, reply.usage)
            session.append_assistant(reply)

            if answer_only:
                if reply.usage.prompt_tokens <= 0:
                    return self._finish(session, "model_error")
                if remaining(session)[0] < 0:
                    return self._finish(session, "budget_exceeded")
                if reply.tool_calls:
                    return self._finish(session, "output_blocked")

            if not reply.tool_calls:
                outcome = self._before_output(reply.text, session)
                if outcome.action == "revise" and session.output_revisions < MAX_OUTPUT_REVISIONS:
                    session.output_revisions += 1
                    answer_only = "final_check" in (outcome.details or {})
                    revising = True
                    session.append_user(f"<revision_request>{outcome.message}</revision_request>")
                    continue
                if outcome.action == "block":
                    return self._finish(session, "output_blocked")
                answer = outcome.replacement or reply.text
                emit(self.events, session, "final_answer", text=answer)
                return self._finish(session, "completed", answer)

            for call in reply.tool_calls:
                if probe:
                    left, calls = remaining(session)
                    emit(
                        self.events,
                        session,
                        "budget_tool",
                        tool_call_id=call.id,
                        remaining_tokens=left,
                        calls_left=calls,
                        would_block=left <= 0 or calls <= 0,
                    )
                refused = control.refusal(session, call) if control else None
                if refused:
                    emit(
                        self.events,
                        session,
                        "budget_action",
                        action="block_tool",
                        tool=call.name,
                        tool_call_id=call.id,
                        reason=refused,
                    )
                    result = ToolResult.failure("blocked_by_hook", refused, retryable=False)
                else:
                    session.budget.charge(tool_calls=1)
                    result = self.dispatcher.execute(call, session)
                    if control:
                        control.observe(call, result)
                session.append_tool(call.id, result)
                if probe:
                    if result.error and result.error.code == "timeout":
                        timeout = True
                    if call.name == probe.closing_tool and result.ok:
                        closing_base = reply.usage.prompt_tokens + reply.usage.completion_tokens
            reminder = planning.after_round(session, {call.name for call in reply.tool_calls})
            if reminder:
                session.append_user(reminder)
            if pause_on_submit and not session.parent_id and control and control.submitted:
                return self._finish(session, "submitted")
            if session.budget.exceeded() and not (
                control
                and control.policy.active
                and control.submitted
                and remaining(session)[0] > 0
            ):
                return self._finish(session, "budget_exceeded")
        return self._finish(session, "max_turns")

    def _before_output(self, answer: str, session: Session) -> HookOutcome:
        """回答发出前检查。检查函数出错时拦下回答，而不是带着未检查的内容发出去。"""
        if self.hooks is None or not self.hooks.before_output:
            return HookOutcome()
        try:
            outcome = self.hooks.run_before_output(answer, session)
        except Exception as exc:  # noqa: BLE001
            outcome = HookOutcome("block", f"回答发出前检查出错：{exc}")
        emit(self.events, session, "hook_result", stage="before_output", action=outcome.action,
             message=outcome.message, replaced=outcome.replacement is not None,
             details=outcome.details)  # fmt: skip
        return outcome

    def _record(self, session: Session, reply: ModelReply, sent: int) -> None:
        session.usage = session.usage + reply.usage
        if reply.usage.prompt_tokens > 0:  # 下一次估算以本次实际输入 token 为基准
            session.context_baseline = (reply.usage.prompt_tokens, sent)
        session.budget.charge(tokens=reply.usage.prompt_tokens + reply.usage.completion_tokens)
        emit(
            self.events,
            session,
            "model_response",
            model=reply.model,
            system_fingerprint=reply.system_fingerprint,
            finish_reason=reply.finish_reason,
            usage=asdict(reply.usage),
            transport_retries=reply.transport_retries,
            tool_calls=[call.name for call in reply.tool_calls],
            reasoning=reply.reasoning,
        )

    def _finish(self, session: Session, reason: StopReason, answer: str | None = None) -> RunResult:
        emit(self.events, session, "session_end", stop_reason=reason, usage=asdict(session.usage))
        if self.store is not None:
            status = "completed" if reason == "completed" else "stopped"
            self.store.save(session, status=status, stop_reason=reason)
        return RunResult(session_id=session.id, stop_reason=reason, answer=answer)
