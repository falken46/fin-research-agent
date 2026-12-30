"""单次工具调用的完整流水线。docs/architecture.md §4.2。

  1 工具是否已注册且在当前会话启用   → tool_not_available
  2 解析参数 JSON                     → invalid_arguments
  3 Pydantic 校验                     → invalid_arguments（带逐字段原因）
  4 权限规则与人工批准                 → permission_denied / approval_rejected
  5 调用前检查                         → blocked_by_hook
  6 执行（带超时）                      → tool_error / timeout
  7 调用后检查
  8 大结果外置（data["rows"] 过大时存为 Parquet，只回摘要）
  9 写事件

可用性检查放在最前：未注册的工具没有参数模型，无从校验。

迁移状态：mini-claude-code 的 ToolRegistry.dispatch 只做了第 6 步，并把异常转成 "ERROR:" 字符串。
本模块取代它：错误带错误码与是否可重试，模型能据此改正，评测也能按原因分类。
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from harness.approval import ApprovalRequest, AutoDeny, operation_id
from harness.artifacts import offload_if_large
from harness.checkpoint import CheckpointError
from harness.contracts import ToolCall, ToolContext, ToolResult
from harness.events import emit
from harness.hooks import HookOutcome

if TYPE_CHECKING:
    from harness.approval import ApprovalProvider
    from harness.artifacts import ArtifactStore
    from harness.events import EventSink
    from harness.hooks import HookRegistry
    from harness.loop import Agent
    from harness.policy import Policy
    from harness.session import Session
    from harness.tools import Registry, ToolSpec

# 同一工具连续这么多次参数错误之后，再错就返回 retryable=False，防止模型原地打转
MAX_CONSECUTIVE_INVALID = 2


class Dispatcher:
    """将工具错误转为 ToolResult。持久化失败必须向上传播，阻止继续执行。"""

    def __init__(
        self,
        *,
        registry: Registry,
        events: EventSink | None = None,
        config: dict[str, Any] | None = None,
        policy: Policy | None = None,
        approval: ApprovalProvider | None = None,
        hooks: HookRegistry | None = None,
        artifacts: ArtifactStore | None = None,
    ) -> None:
        self.registry = registry
        self.events = events
        self.config = config or {}
        self.policy = policy
        self.approval = approval
        self.hooks = hooks
        self.artifacts = artifacts
        self._approval_checkpoint: Callable[[str, bool | None], None] | None = None

    def with_approval(self, approval: ApprovalProvider) -> Dispatcher:
        """同一套规则、检查、产物与配置，只换批准提供者（子会话固定自动拒绝）。"""
        clone = copy.copy(self)
        clone.approval = approval
        return clone

    def with_approval_checkpoint(self, callback: Callable[[str, bool | None], None]) -> Dispatcher:
        """每次运行单独绑定，避免并发任务或子会话改写其他会话的进度。"""
        clone = copy.copy(self)
        clone._approval_checkpoint = callback
        return clone

    def execute(self, call: ToolCall, session: Session) -> ToolResult:
        emit(self.events, session, "tool_call_proposed",
             tool_call_id=call.id, tool=call.name, arguments=call.arguments)  # fmt: skip
        spec = self.registry.get(call.name)
        if spec is None or call.name not in session.enabled_tools:
            result = ToolResult.failure(
                "tool_not_available", f"当前会话没有可用的工具：{call.name}", retryable=False
            )
            return self._finish(call, session, result, duration_ms=0)

        args = self._parse(spec, call, session)
        if isinstance(args, ToolResult):
            return self._finish(call, session, args, duration_ms=0)
        session.invalid_streaks[call.name] = 0

        return self._dispatch(spec, args, call, session)

    def _dispatch(
        self, spec: ToolSpec, args: BaseModel, call: ToolCall, session: Session
    ) -> ToolResult:
        refused = self._authorize(spec, call, session)
        approved = session.execution if self._approval_checkpoint else None
        refused = refused or self._before_tool(call, session)
        if refused is not None:
            return self._finish(call, session, refused, duration_ms=0)
        if approved and approved.operation_id:
            if session.execution is not approved or not approved.approval_granted:
                raise CheckpointError("执行前审批记录发生变化")
            self._check_binding(spec, call, session)

        started = time.monotonic()
        emit(self.events, session, "tool_started", tool_call_id=call.id, tool=call.name)
        result = self._after_tool(call, self._run(spec, args, call, session), session)
        result = self._offload(call, result, session)
        return self._finish(call, session, result, int((time.monotonic() - started) * 1000))

    def _context(self, call: ToolCall, session: Session) -> ToolContext:
        state = session.execution
        binding = (
            state.operation_id
            if self._approval_checkpoint
            and state
            and state.approval_granted
            and state.current_tool_id == call.id
            else None
        )
        return ToolContext(
            session=session,
            config=self.config,
            events=self.events,
            artifacts=self.artifacts,
            call=call,
            operation_id=binding,
        )

    def _check_binding(self, spec: ToolSpec, call: ToolCall, session: Session) -> str:
        if not self.policy or call.name not in session.enabled_tools:
            raise CheckpointError("工具或权限配置已变化")
        verdict = self.policy.evaluate(spec.name, spec.risk)
        identity = operation_id(session, call, verdict.reason, self.config.get("outbox"), spec)
        if verdict.decision != "ask" or identity != session.execution.operation_id:
            raise CheckpointError("审批对象、参数、目标或权限已发生变化")
        return verdict.reason

    @staticmethod
    def _decision_record(session: Session, call: ToolCall, reason: str) -> dict:
        state = session.execution
        identity = state.operation_id
        record = session.approvals[-1] if session.approvals else {}
        if (
            record.get("operation_id") != identity
            or record.get("tool_call_id") != call.id
            or record.get("tool") != call.name
            or record.get("turn") != session.turn
            or record.get("reason") != reason
            or record.get("approved") is not state.approval_granted
        ):
            raise CheckpointError("审批回执和待核对操作不一致")
        return record

    def resume_child(self, agent: Agent, call: ToolCall, session: Session) -> ToolResult | None:
        from harness.subagent import SpawnSubagentArgs, resume_subagent

        spec = self.registry.get(call.name)
        state = session.execution
        if (
            call.name != "spawn_subagent"
            or not spec
            or spec.child_prompt is None
            or call.name not in session.enabled_tools
            or not self._approval_checkpoint
            or not state
            or not state.child
            or state.current_tool_id != call.id
        ):
            raise CheckpointError("当前子任务不允许续接")
        if state.operation_id:
            reason = self._check_binding(spec, call, session)
            self._decision_record(session, call, reason)
            if not state.approval_granted:
                raise CheckpointError("子任务没有匹配的审批")
        elif self.policy and self.policy.evaluate(spec.name, spec.risk).decision != "allow":
            raise CheckpointError("子任务权限未通过")
        try:
            args = SpawnSubagentArgs.model_validate_json(call.arguments)
        except ValueError as exc:
            raise CheckpointError("派生请求参数不完整") from exc
        result = resume_subagent(agent, spec.child_prompt, session, args)
        if result is None:
            return None
        result = self._offload(call, self._after_tool(call, result, session), session)
        emit(
            self.events,
            session,
            "tool_reconciled",
            tool=call.name,
            tool_call_id=call.id,
            operation_id=state.child.binding,
            decision="verified",
            ok=result.ok,
            error_code=result.error.code if result.error else None,
            content=result.to_content(),
        )
        return result

    def resume_bound(self, call: ToolCall, session: Session, *, ask: bool) -> ToolResult | None:
        """只处理已计次的原调用。等待状态可重新询问，已决状态只能核对。"""
        state = session.execution
        spec = self.registry.get(call.name)
        if (
            not state
            or not state.operation_id
            or not self._approval_checkpoint
            or not spec
            or call.name not in session.enabled_tools
            or not self.policy
            or state.phase != ("waiting_approval" if ask else "tool_pending")
        ):
            raise CheckpointError("找不到相符的审批检查点")
        reason = self._check_binding(spec, call, session)
        identity = state.operation_id
        args = self._parse(spec, call, session)
        if isinstance(args, ToolResult):
            raise CheckpointError("恢复时工具参数校验失败")
        if ask:
            return self._dispatch(spec, args, call, session)
        record = self._decision_record(session, call, reason)
        if not state.approval_granted:
            result = self._rejected(record)
        else:
            if spec.reconcile is None:
                return None
            try:
                checked = spec.reconcile(args, self._context(call, session))
            except (OSError, ValueError):
                return None
            if not isinstance(checked, ToolResult) or not checked.ok:
                return None
            # 业务副作用已由回执确认，仍须通过原返回值检查。
            result = self._after_tool(call, checked, session)
            result = self._offload(call, result, session)
        emit(
            self.events,
            session,
            "tool_reconciled",
            tool=call.name,
            tool_call_id=call.id,
            operation_id=identity,
            decision="verified" if state.approval_granted else "rejected",
            ok=result.ok,
            error_code=result.error.code if result.error else None,
            content=result.to_content(),
        )
        # 上一次退出可能发生在 tool_finished 写入后，核对结果使用独立事件。
        return result

    def _offload(self, call: ToolCall, result: ToolResult, session: Session) -> ToolResult:
        """第 8 步。config["offload"] 为 False 时关闭（实验二的对照组）。"""
        if self.artifacts is None or not self.config.get("offload", True):
            return result
        try:
            result, artifact_id = offload_if_large(self.artifacts, session.id, call.name, result)
        except Exception as exc:  # noqa: BLE001 —— 外置失败时不能把大结果原样塞回上下文
            # 异常信息可能带着数据里的值，只写 trace，回给模型的只有异常类型
            emit(self.events, session, "error", source="offload", tool_call_id=call.id,
                 message=f"{type(exc).__name__}: {exc}")  # fmt: skip
            message = f"大结果外置失败（{type(exc).__name__}），结果未返回；请缩小查询范围后重试"
            return ToolResult.failure("tool_error", message, retryable=False)
        if artifact_id is not None:
            emit(self.events, session, "artifact_created", tool_call_id=call.id, tool=call.name,
                 artifact_id=artifact_id, rows=result.summary["rows"])  # fmt: skip
        return result

    def _before_tool(self, call: ToolCall, session: Session) -> ToolResult | None:
        """第 5 步。检查函数出错按拦截处理。"""
        if self.hooks is None or not self.hooks.before_tool:
            return None
        try:
            outcome = self.hooks.run_before_tool(call, session)
        except Exception as exc:  # noqa: BLE001
            outcome = HookOutcome("block", f"调用前检查出错，按拦截处理：{exc}")
        emit(self.events, session, "hook_result", stage="before_tool", tool_call_id=call.id,
             action=outcome.action, message=outcome.message)  # fmt: skip
        if outcome.action == "continue":
            return None
        message = outcome.message or "被调用前检查拦下"
        return ToolResult.failure("blocked_by_hook", message, retryable=False)

    def _after_tool(self, call: ToolCall, result: ToolResult, session: Session) -> ToolResult:
        """第 7 步。检查函数出错时不交出原结果，按工具错误处理。"""
        if self.hooks is None or not self.hooks.after_tool:
            return result
        try:
            return self.hooks.run_after_tool(call, result, session)
        except Exception as exc:  # noqa: BLE001
            emit(self.events, session, "hook_result", stage="after_tool", tool_call_id=call.id,
                 action="block", message=str(exc))  # fmt: skip
            return ToolResult.failure("tool_error", f"调用后检查出错：{exc}", retryable=False)

    def _parse(self, spec: ToolSpec, call: ToolCall, session: Session) -> BaseModel | ToolResult:
        """第 2、3 步。失败时累计连续错误次数，超过上限后不再允许重试。"""
        try:
            raw = json.loads(call.arguments) if call.arguments.strip() else {}
            if not isinstance(raw, dict):
                raise ValueError("参数必须是 JSON 对象")
            return spec.args_model.model_validate(raw)
        except (ValueError, ValidationError) as exc:  # ValidationError 是 ValueError 的子类
            streak = session.invalid_streaks.get(call.name, 0) + 1
            session.invalid_streaks[call.name] = streak
            message = _describe_invalid(exc)
            emit(self.events, session, "arg_validation_failed",
                 tool_call_id=call.id, tool=call.name, message=message, streak=streak)  # fmt: skip
            return ToolResult.failure(
                "invalid_arguments", message, retryable=streak <= MAX_CONSECUTIVE_INVALID
            )
        except Exception as exc:  # noqa: BLE001 —— 工具定义本身有误，不是模型传错参数
            return ToolResult.failure(
                "tool_error", f"工具定义错误：{type(exc).__name__}: {exc}", retryable=False
            )

    def _authorize(self, spec: ToolSpec, call: ToolCall, session: Session) -> ToolResult | None:
        """第 4 步。放行返回 None；拒绝返回错误结果。没有规则时放行（仅用于单元测试组装）。"""
        if self.policy is None:
            return None
        verdict = self.policy.evaluate(spec.name, spec.risk)
        emit(self.events, session, "policy_decision", tool_call_id=call.id, tool=spec.name,
             risk=spec.risk, decision=verdict.decision, reason=verdict.reason)  # fmt: skip
        state = session.execution
        if state and state.phase == "waiting_approval" and verdict.decision != "ask":
            raise CheckpointError("等待审批的权限规则已变化")
        if verdict.decision == "deny":
            return ToolResult.failure(
                "permission_denied", f"权限规则不允许调用 {spec.name}：{verdict.reason}",
                retryable=False,
            )  # fmt: skip
        if verdict.decision == "allow":
            return None

        provider = self.approval or AutoDeny()  # 需要批准却没有人可问时，按拒绝处理
        emit(self.events, session, "approval_requested",
             tool_call_id=call.id, tool=spec.name, reason=verdict.reason)  # fmt: skip
        binding = None
        outbox = self.config.get("outbox")
        if self._approval_checkpoint is not None:
            binding = operation_id(session, call, verdict.reason, outbox, spec)
            self._approval_checkpoint(binding, None)
        target = (
            str(Path(outbox).resolve() / session.id) if spec.risk == "export" and outbox else None
        )
        decision = provider.request(
            ApprovalRequest(session.id, call, verdict.reason, binding, target)
        )
        if type(decision.approved) is not bool:
            raise CheckpointError("没有明确的审批决定")
        if binding is not None and (
            not self.policy
            or self.policy.evaluate(spec.name, spec.risk) != verdict
            or call.name not in session.enabled_tools
            or operation_id(session, call, verdict.reason, self.config.get("outbox"), spec)
            != binding
        ):
            raise CheckpointError("审批期间运行范围变化，未执行")
        record = {
            "tool_call_id": call.id,
            "tool": spec.name,
            "approved": decision.approved,
            "approver": decision.approver,
            "note": decision.note,
            "reason": verdict.reason,
        }
        if binding is not None:
            record["operation_id"] = binding
            record["turn"] = session.turn
        session.approvals.append(record)
        emit(self.events, session, "approval_resolved", **record)
        if self._approval_checkpoint is not None:
            self._approval_checkpoint(binding, decision.approved)
        if decision.approved:
            return None
        return self._rejected(record)

    @staticmethod
    def _rejected(record: dict) -> ToolResult:
        return ToolResult.failure(
            "approval_rejected",
            f"人工批准未通过（{record['approver']}）：{record['note'] or '拒绝'}",
            retryable=False,
        )

    def _run(self, spec: ToolSpec, args: BaseModel, call: ToolCall, session: Session) -> ToolResult:
        """第 6 步。超时后不再等待结果（线程无法强杀，只读查询在后台结束即可）。"""
        ctx = self._context(call, session)
        # 子任务会持有父预算及写事务，不能超时后放任线程继续改写已释放的会话。
        linked = spec.child_prompt is not None and self._approval_checkpoint is not None
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            result = pool.submit(spec.handler, args, ctx).result(timeout=spec.timeout_s)
        except CheckpointError:
            raise
        except FutureTimeout:
            if linked:
                raise CheckpointError("子任务超时，待执行线程结束后从父会话核对") from None
            return ToolResult.failure(
                "timeout", f"工具执行超过 {spec.timeout_s:g} 秒", retryable=False
            )
        except Exception as exc:  # noqa: BLE001
            if linked and session.execution and session.execution.child:
                raise CheckpointError("子任务执行中断，须从父会话核对") from exc
            return ToolResult.failure("tool_error", f"{type(exc).__name__}: {exc}", retryable=False)
        finally:
            pool.shutdown(wait=linked, cancel_futures=True)
        if not isinstance(result, ToolResult):
            return ToolResult.failure("tool_error", "工具返回值不是 ToolResult", retryable=False)
        return result

    def _finish(
        self, call: ToolCall, session: Session, result: ToolResult, duration_ms: int
    ) -> ToolResult:
        """第 9 步：记录结果。content 就是回传给模型的内容，trace 据此可以完整还原对话。"""
        emit(
            self.events,
            session,
            "tool_finished",
            tool_call_id=call.id,
            tool=call.name,
            ok=result.ok,
            error_code=result.error.code if result.error else None,
            duration_ms=duration_ms,
            content=result.to_content(),
        )
        return result


def _describe_invalid(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [
            f"{'.'.join(str(p) for p in err['loc']) or '(根)'}：{err['msg']}"
            for err in exc.errors()
        ]
        return "参数校验失败 —— " + "；".join(parts)
    return f"参数不是合法的 JSON 对象：{exc}"
