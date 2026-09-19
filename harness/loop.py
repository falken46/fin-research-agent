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
from harness.context import ContextManager
from harness.contracts import ModelReply, RunResult, StopReason
from harness.dispatcher import Dispatcher
from harness.events import EventSink, emit
from harness.hooks import HookOutcome, HookRegistry
from harness.model import ChatModel, ModelError
from harness.session import Session, SessionStore
from harness.tools import Registry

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

    def run(self, session: Session, user_input: str) -> RunResult:
        session.append_user(user_input)
        tools = self.registry.schemas(session.enabled_tools)  # 一次运行内固定，保持前缀稳定
        emit(self.events, session, "session_start", profile=session.profile, question=user_input,
             tools=[t["function"]["name"] for t in tools], snapshot_sha=session.snapshot_sha,
             prompt_version=session.prompt_version)  # fmt: skip
        prefix_chars = len(self.system_prompt) + len(json.dumps(tools, ensure_ascii=False))

        for _ in range(session.budget.max_turns):
            session.turn += 1
            if self.context is not None:
                self.context.prepare(session, prefix_chars)
            sent = len(session.messages)
            emit(self.events, session, "model_request", messages=sent)
            try:
                reply = self.model.complete(
                    system=self.system_prompt, messages=session.messages, tools=tools
                )
            except ModelError as exc:
                emit(self.events, session, "error", source="model", message=str(exc))
                return self._finish(session, "model_error")
            self._record(session, reply, sent)
            session.append_assistant(reply)

            if not reply.tool_calls:
                outcome = self._before_output(reply.text, session)
                if outcome.action == "revise" and session.output_revisions < MAX_OUTPUT_REVISIONS:
                    session.output_revisions += 1
                    session.append_user(f"<revision_request>{outcome.message}</revision_request>")
                    continue
                if outcome.action == "block":
                    return self._finish(session, "output_blocked")
                answer = outcome.replacement or reply.text
                emit(self.events, session, "final_answer", text=answer)
                return self._finish(session, "completed", answer)

            for call in reply.tool_calls:
                session.budget.charge(tool_calls=1)
                session.append_tool(call.id, self.dispatcher.execute(call, session))
            reminder = planning.after_round(session, {call.name for call in reply.tool_calls})
            if reminder:
                session.append_user(reminder)
            if session.budget.exceeded():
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
