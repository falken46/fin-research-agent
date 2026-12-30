"""主循环。docs/architecture.md §4.1。

迁移自 mini-claude-code 的 agent_loop，保留「模型要工具就执行、不要就结束」的骨架。改动：
- 结束条件从 Anthropic 的 stop_reason == "tool_use" 改为看回复里有没有 tool_calls（OpenAI 兼容）
- 工具执行交给 Dispatcher，错误以结构化结果回传，循环本身不处理工具细节
- 轮数、工具调用数、token 三种预算；停止原因分类，只有 completed 算成功
- system prompt 与工具列表在一次运行内固定不变，计划提醒追加在消息末尾，保持前缀稳定
- 回答发出前检查：可放行（可替换回答）、要求改写（每次运行最多一次）或拦下（output_blocked）
- 每次调用模型前交给 ContextManager 估算上下文，超阈值时压缩较早的历史
- 子 Agent 调用的也是本循环的 run（subagent.py），不另写循环
- 持久化开启时在请求、工具、审批和输出边界记录下一步，未确认结果不自动重发
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass

from harness import parallel, planning
from harness import resume as recovery
from harness.approval import ApprovalDeferred
from harness.budget_policy import BudgetPolicy, Control
from harness.budget_probe import BudgetProbe, remaining
from harness.budget_stages import StagedControl, StagedPolicy
from harness.checkpoint import CheckpointError
from harness.context import TOKENS_PER_CHAR, ContextManager, estimate_tokens, message_chars
from harness.contracts import ModelReply, RunResult, StopReason, ToolCall, ToolResult
from harness.delivery import delivery_error
from harness.dispatcher import Dispatcher
from harness.events import EventSink, emit
from harness.family_store import FamilyStore
from harness.hooks import HookOutcome, HookRegistry
from harness.model import ChatModel, ModelError, OpenAICompatibleModel
from harness.progress import LoopProgress
from harness.ready_policy import ReadyPolicy
from harness.request_budget import request_limit
from harness.request_view import InvalidStep, RequestIdentity, StepRequest, request_scope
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
    _linked_parent: Session | None = None
    parallel_subagents: int = 1
    _family: FamilyStore | None = None
    evidence_close: Callable[[Session, Session | None, SessionStore], str | None] | None = None
    verify_delivery: Callable[[str, Session, SessionStore], bool] | None = None
    step_request: Callable[[Session, Session], StepRequest | None] | None = None

    local_close_plan: Callable[[Session], bool] | None = None
    first_dispatch: Callable[[Session], tuple[ToolCall, ...]] | None = None
    adjust_parent_reserve: bool = True
    retry_mixed_step: bool = False
    wait_for_sibling: bool = False

    def can_close_locally(self, session: Session) -> bool:
        return bool(
            self.store
            and self.step_request
            and self.verify_delivery
            and self.evidence_close
            and self.local_close_plan
            and self.local_close_plan(session)
        )

    def run(self, session: Session, user_input: str, *, pause_on_submit: bool = False) -> RunResult:
        if type(self.parallel_subagents) is not int or not 1 <= self.parallel_subagents <= 4:
            raise CheckpointError("子任务并发数应为 1 至 4")
        if self.parallel_subagents > 1 and self.store is None:
            raise CheckpointError("并发派生需要持久化会话")
        if session.execution is not None or session.status != "running":
            raise CheckpointError("run 只用于新任务，已有执行记录不能从头重放")
        lock = self.store.exclusive(session.id) if self.store else nullcontext()
        with lock:
            session.append_user(user_input)
            return self._drive(session, user_input, pause_on_submit)

    def resume(self, session_id: str, *, request_approval: bool = False) -> RunResult:
        """锁内重读当前检查点，不接收外部 Session、预算或追加的用户输入。"""
        if self.store is None:
            raise CheckpointError("没有启用会话存储")
        with self.store.exclusive(session_id):
            session = self.store.load(session_id)
            recovery.sync_trace(self.events, session)
            action, reason = recovery.decision(self, session, request_approval=request_approval)
            recovery.record(self.events, session, action, reason)
            if reason == "runtime_changed":
                raise CheckpointError("运行配置已变化，请核对快照、提示、模型、工具与权限")
            if action == "review":
                result = RunResult(session.id, "needs_review")
            elif action == "await_approval":
                result = RunResult(session.id, "awaiting_approval")
            elif action in ("done", "stop"):
                result = RunResult(session.id, session.stop_reason, session.execution.final_answer)
            else:
                result = self._drive(session, None, session.execution.pause_on_submit)
            recovery.record(self.events, session, action, reason, result=result.stop_reason)
            return result

    def _drive(self, session: Session, user_input: str | None, pause_on_submit: bool) -> RunResult:
        try:
            return self._loop(session, user_input, pause_on_submit)
        except ApprovalDeferred:
            if not session.execution or session.execution.phase != "waiting_approval":
                raise CheckpointError("没有持久化的待审批记录") from None
            return RunResult(session.id, "awaiting_approval")

    def _loop(self, session: Session, user_input: str | None, pause_on_submit: bool) -> RunResult:
        tools = self.registry.schemas(session.enabled_tools)  # 一次运行内固定，保持前缀稳定
        prefix_chars = len(self.system_prompt) + len(json.dumps(tools, ensure_ascii=False))

        bounded = (
            self._family is not None
            or self.parallel_subagents > 1
            or bool(session.parent_id)
            or isinstance(self.model, OpenAICompatibleModel)
        )
        # 受限请求统一使用本机摘要，避免压缩产生另一次无法限额的请求。
        context = ContextManager(events=self.events) if bounded and self.context else self.context
        probe = self.budget_probe
        control = None
        staged = None
        if isinstance(self.budget_policy, StagedPolicy):
            if isinstance(self.budget_policy, ReadyPolicy):
                staged = self.budget_policy.control(events=self.events, tools=tools)
            else:
                controller = (
                    WorkControl if isinstance(self.budget_policy, WorkPolicy) else StagedControl
                )
                staged = controller(policy=self.budget_policy, events=self.events, tools=tools)
            control = staged
        elif self.budget_policy:
            control = Control(self.budget_policy, self.events)
        progress = LoopProgress(
            session,
            self.store,
            control,
            pause_on_submit,
            parent=self._linked_parent,
            family=self._family,
            parallelism=self.parallel_subagents,
        )
        dispatcher = (
            self.dispatcher.with_approval_checkpoint(progress.approval)
            if self.store is not None
            else self.dispatcher
        )

        def finish(reason: StopReason, answer: str | None = None) -> RunResult:
            return self._finish(session, reason, answer, progress=progress)

        def exhausted() -> bool:
            # 已提交且只剩纯文本回复时仍可使用未花完的 token，不能再调工具。
            return session.budget.exceeded() and not (
                control
                and control.policy.active
                and control.submitted
                and remaining(session)[0] > 0
            )

        def unresolved_child() -> bool:
            # 已保存的子任务有未确认调用时，连续运行与重启必须在同一位置暂停。
            if self._family is not None and (self._family.halted.is_set() or progress.unresolved):
                return True
            return (
                self.store is not None
                and bool(progress.unresolved)
                and (
                    self._linked_parent is not None
                    or any(item.startswith("child:") for item in progress.unresolved)
                )
            )

        def accept(call: ToolCall, result: ToolResult) -> None:
            session.append_tool(call.id, result)
            if probe:
                if result.error and result.error.code == "timeout":
                    progress.timeout = True
                if call.name == probe.closing_tool and result.ok:
                    progress.closing_base = progress.reply_tokens
            progress.tool_returned(result)

        saved = session.execution
        if saved is None:
            if self.store:
                progress.runtime_key = recovery.runtime_key(self, session, tools)
            progress.save("ready")
            emit(
                self.events,
                session,
                "session_start",
                profile=session.profile,
                question=user_input,
                tools=[t["function"]["name"] for t in tools],
                snapshot_sha=session.snapshot_sha,
                prompt_version=session.prompt_version,
            )
            phase = "ready"
        else:
            progress.runtime_key = saved.runtime_key
            progress.restore(saved)
            phase = saved.phase
        calls = ()
        answer = None
        if phase in {"tools_pending", "tools_done", "waiting_approval", "tool_pending"}:
            calls = recovery.saved_calls(session)
        elif phase == "output_ready":
            answer = saved.final_answer

        while True:
            if unresolved_child():
                return RunResult(session.id, "needs_review")
            if phase in {"ready", "revising"}:
                if session.turn >= session.budget.max_turns:
                    return finish("max_turns")
                if (saved or self._linked_parent) and exhausted():
                    return finish("budget_exceeded")
                session.turn += 1
                progress.compacted = False
                if context is not None and not (
                    control and control.skip_summary(session, prefix_chars)
                ):
                    tokens_before = session.budget.used_tokens
                    compacted = context.prepare(
                        session, prefix_chars, probe, before_summary=progress.before_summary
                    )
                    progress.after_context(compacted, tokens_before)
                phase = "summary_done"

            if (
                phase == "summary_done"
                and session.turn == 1
                and not session.parent_id
                and self.first_dispatch
                and self.parallel_subagents >= 2
                and self.store
                and self.verify_delivery
                and self.evidence_close
                and self.local_close_plan
                and self.step_request
                and not control
                and not unresolved_child()
                and not exhausted()
            ):
                initial = self.first_dispatch(session)
                if initial and parallel.candidates(self, session, initial):
                    # 复用工具消息与检查点协议，不产生模型请求、响应或 token 计量。
                    if session.execution.phase == "ready":
                        progress.save("summary_done")
                    plan_msg = ModelReply(text="", tool_calls=initial)
                    session.append_assistant(plan_msg)
                    emit(
                        self.events,
                        session,
                        "budget_action",
                        action="planned_dispatch",
                        members=len(initial),
                        calls=[c.id for c in initial],
                    )
                    progress.start_tools(plan_msg)
                    calls = initial
                    phase = "tools_pending"

            if phase == "summary_done":
                if unresolved_child():
                    return RunResult(session.id, "needs_review")
                if (saved or self._linked_parent) and exhausted():
                    return finish("budget_exceeded")
                if control and not control.prepare(session, prefix_chars, self.dispatcher):
                    return finish("budget_exceeded")
                available = staged.exploration_tools if staged else tools
                if control and control.limited:
                    available = (
                        []
                        if control.submitted or session.parent_id
                        else [t for t in tools if t["function"]["name"] == control.policy.submit]
                    )
                if progress.answer_only:
                    available = []
                    if (
                        remaining(session)[0]
                        < estimate_tokens(session, len(self.system_prompt)) + 512
                    ):
                        return finish("budget_exceeded")
                step = None
                messages = session.messages
                view_tokens = None
                parent = self._family.parent if self._family else self._linked_parent
                if (
                    parent is not None
                    and self.step_request
                    and not control
                    and not progress.answer_only
                ):
                    try:
                        step = self.step_request(session, parent)
                    except InvalidStep:
                        emit(self.events, session, "closing_rejected", reason="invalid_step")
                        return finish("output_blocked")
                if step is not None:
                    available = [t for t in available if t["function"]["name"] == step.tool]
                    if not available:
                        return finish("output_blocked")
                    instruction = step.instruction
                    if self.retry_mixed_step and session.turn == session.budget.used_tool_calls + 2:
                        instruction += " 只发起这一个查询，不要附带 load_skill。"
                    messages = [{"role": "user", "content": instruction}]
                    view_tokens = max(
                        int((prefix_chars + message_chars(messages)) * TOKENS_PER_CHAR),
                        session.context_baseline[0] if session.context_baseline else 0,
                    )
                    emit(
                        self.events,
                        session,
                        "budget_action",
                        action="step_request",
                        prompt=view_tokens,
                        history=len(session.messages),
                        tool=step.tool,
                    )
                output_limit = None
                if bounded or session.subagents_spawned:
                    output_limit = request_limit(
                        session,
                        prefix_chars,
                        self._family,
                        self.events,
                        view_tokens=view_tokens,
                        wait_for_sibling=self.wait_for_sibling and step is not None,
                    )
                    if not output_limit:
                        return finish("budget_exceeded")
                forecast = None
                if probe:
                    kind = "closing" if progress.closing_base is not None else "agent"
                    forecast = probe.start(
                        self.events,
                        session,
                        "revision" if progress.revising else kind,
                        staged.prompt
                        if staged
                        else (view_tokens or estimate_tokens(session, prefix_chars)),
                        None if progress.compacted or staged else progress.closing_base,
                        progress.timeout,
                    )
                sent = len(messages)
                emit(self.events, session, "model_request", messages=sent)
                progress.save("model_pending")
                progress.closing_base = None
                progress.timeout = progress.revising = False
                try:
                    model = self.model
                    if output_limit is not None and isinstance(model, OpenAICompatibleModel):
                        model = model.with_output_limit(output_limit)
                    identity = RequestIdentity(session.id, session.turn, session.event_seq)
                    with request_scope(identity):
                        reply = model.complete(
                            system=self.system_prompt, messages=messages, tools=available
                        )
                except ModelError as exc:
                    if forecast:
                        forecast.finish(self.events, session, None)
                    emit(self.events, session, "error", source="model", message=str(exc))
                    return finish("model_error")
                self._record(session, reply, sent)
                if reply.usage.prompt_tokens <= 0:
                    progress.unknown_model_usage()
                if staged and reply.usage.prompt_tokens > 0:
                    staged.record_prefix(available)
                if forecast:
                    forecast.finish(self.events, session, reply.usage)
                session.append_assistant(reply)
                if output_limit is not None:
                    if (
                        reply.usage.prompt_tokens <= 0
                        or reply.usage.completion_tokens <= 0
                        or reply.transport_retries
                    ):
                        return finish("model_error")
                    if remaining(session)[0] < 0:
                        return finish("budget_exceeded")

                # 单步链每个成功轮恰好入库一次查询。重提后轮次会始终领先一次，
                # 即使在 ready 检查点重启，也不会给同一子会话第二次纠错机会。
                if (
                    self.retry_mixed_step
                    and self._family is not None
                    and step is not None
                    and session.turn == session.budget.used_tool_calls + 1
                    and session.turn < session.budget.max_turns
                    and not progress.unresolved
                    and not exhausted()
                    and step.can_reissue(reply)
                ):
                    emit(
                        self.events,
                        session,
                        "budget_action",
                        action="step_retry",
                        reason="mixed_step",
                        discarded=len(reply.tool_calls),
                    )
                    # 回执和用量保留在审计中，拒绝整轮，不能把未执行的工具写入下一轮对话。
                    session.messages.pop()
                    progress.save("ready")
                    phase = "ready"
                    continue
                if step is not None and not step.matches(reply):
                    emit(self.events, session, "closing_rejected", reason="step_mismatch")
                    return finish("output_blocked")
                if reply.finish_reason in ("length", "content_filter"):
                    return finish("output_blocked")
                if progress.answer_only:
                    if reply.usage.prompt_tokens <= 0:
                        return finish("model_error")
                    if remaining(session)[0] < 0:
                        return finish("budget_exceeded")
                    if reply.tool_calls:
                        return finish("output_blocked")

                if reply.tool_calls:
                    progress.start_tools(reply)
                    calls = reply.tool_calls
                    phase = "tools_pending"
                else:
                    progress.save("output_check")
                    phase = "output_check"

            if phase == "output_check":
                draft = session.messages[-1]["content"]
                outcome = self._before_output(draft, session)
                if outcome.action == "revise" and session.output_revisions < MAX_OUTPUT_REVISIONS:
                    session.output_revisions += 1
                    progress.answer_only = "final_check" in (outcome.details or {})
                    progress.revising = True
                    session.append_user(f"<revision_request>{outcome.message}</revision_request>")
                    if session.turn >= session.budget.max_turns:
                        return finish("max_turns")
                    progress.save("revising")
                    phase = "revising"
                    continue
                if outcome.action == "block":
                    return finish("output_blocked")
                answer = outcome.replacement if outcome.replacement is not None else draft
                error = delivery_error(answer)
                if (
                    not error
                    and self.verify_delivery
                    and self.store
                    and not session.parent_id
                    and not self.verify_delivery(answer, session, self.store)
                ):
                    error = "unverified_delivery"
                if error:
                    emit(self.events, session, "closing_rejected", reason=error)
                    return finish("output_blocked")
                progress.save("output_ready", answer=answer)
                phase = "output_ready"
            if phase == "output_ready":
                emit(self.events, session, "final_answer", text=answer)
                return finish("completed", answer)
            if (phase == "tools_pending" and self.parallel_subagents > 1) or (
                phase == "tool_pending" and session.execution.family
            ):
                outcome = parallel.dispatch(self, session, progress, calls, prefix_chars)
                if outcome == "needs_review":
                    return RunResult(session.id, "needs_review")
                if outcome == "budget_exceeded":
                    return finish("budget_exceeded")
                if outcome == "tools_done":
                    phase = "tools_done"
            if phase in {"waiting_approval", "tool_pending"}:
                # 这一次调用已在中断前占用工具次数，不能再次经过扣账与派发入口。
                call = calls[progress.completed_tools]
                if session.execution.child:
                    result = dispatcher.resume_child(self, call, session)
                else:
                    result = dispatcher.resume_bound(call, session, ask=phase == "waiting_approval")
                if result is None:
                    return RunResult(session.id, "needs_review")
                if control:
                    control.observe(call, result)
                accept(call, result)
                if unresolved_child():
                    return RunResult(session.id, "needs_review")
                phase = session.execution.phase
            if phase not in {"tools_pending", "tools_done"}:
                raise CheckpointError(f"不可续跑的阶段 {phase}")
            for call in calls[progress.completed_tools :]:
                if probe:
                    left, calls_left = remaining(session)
                    emit(
                        self.events,
                        session,
                        "budget_tool",
                        tool_call_id=call.id,
                        remaining_tokens=left,
                        calls_left=calls_left,
                        would_block=left <= 0 or calls_left <= 0,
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
                    spawning = call.name == "spawn_subagent"
                    if spawning and self.store and progress.unresolved:
                        return RunResult(session.id, "needs_review")
                    if (
                        bounded
                        or saved
                        or self._linked_parent
                        or session.subagents_spawned
                        or spawning
                    ) and session.budget.exceeded():
                        return finish("budget_exceeded")
                    session.budget.charge(tool_calls=1)
                    progress.save("tool_pending")
                    result = dispatcher.execute(call, session)
                    if control:
                        control.observe(call, result)
                accept(call, result)
                if unresolved_child():
                    return RunResult(session.id, "needs_review")
            # 只读归约只能使用已经提交的工具结果。仍然走原有检查、修订和终态提交。
            if (
                self.evidence_close
                and self.store
                and not control
                and not progress.unresolved
                and not session.output_revisions
                and remaining(session)[0] >= 0
            ):
                parent = self._family.parent if self._family else self._linked_parent
                local = self.evidence_close(session, parent, self.store)
                if local is not None:
                    session.messages.append({"role": "assistant", "content": local})
                    emit(self.events, session, "budget_action", action="evidence_close")
                    progress.save("output_check")
                    phase = "output_check"
                    continue
                if parent is None and self.can_close_locally(session):
                    # 单批取证已结束。缺证时不得让父模型使用局部摘要猜补。
                    emit(self.events, session, "closing_rejected", reason="incomplete_evidence")
                    return finish("output_blocked")
            reminder = planning.after_round(session, {call.name for call in calls})
            if reminder:
                session.append_user(reminder)
            if pause_on_submit and not session.parent_id and control and control.submitted:
                return finish("submitted")
            if exhausted():
                return finish("budget_exceeded")
            if session.turn < session.budget.max_turns:
                progress.save("ready")
                phase = "ready"
            else:
                return finish("max_turns")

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
            **(
                {"reasoning_tokens": reply.reasoning_tokens}
                if reply.reasoning_tokens is not None
                else {}
            ),
        )

    def _finish(
        self,
        session: Session,
        reason: StopReason,
        answer: str | None = None,
        *,
        progress: LoopProgress | None = None,
    ) -> RunResult:
        emit(self.events, session, "session_end", stop_reason=reason, usage=asdict(session.usage))
        if self.store is not None:
            status = "completed" if reason == "completed" else "stopped"
            if progress is None:
                self.store.save(session, status=status, stop_reason=reason)
            else:
                if reason == "model_error":
                    progress.unknown_model_usage()
                progress.save(status, reason=reason, answer=answer)
        return RunResult(session_id=session.id, stop_reason=reason, answer=answer)
