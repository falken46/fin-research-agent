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
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ValidationError

from harness.approval import ApprovalRequest, AutoDeny
from harness.artifacts import offload_if_large
from harness.contracts import ToolCall, ToolContext, ToolResult
from harness.events import emit
from harness.hooks import HookOutcome

if TYPE_CHECKING:
    from harness.approval import ApprovalProvider
    from harness.artifacts import ArtifactStore
    from harness.events import EventSink
    from harness.hooks import HookRegistry
    from harness.policy import Policy
    from harness.session import Session
    from harness.tools import Registry, ToolSpec

# 同一工具连续这么多次参数错误之后，再错就返回 retryable=False，防止模型原地打转
MAX_CONSECUTIVE_INVALID = 2


class Dispatcher:
    """把模型的一次 ToolCall 变成一个 ToolResult，永不向主循环抛异常。"""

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

    def with_approval(self, approval: ApprovalProvider) -> Dispatcher:
        """同一套规则、检查、产物与配置，只换批准提供者（子会话固定自动拒绝）。"""
        clone = copy.copy(self)
        clone.approval = approval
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

        refused = self._authorize(spec, call, session) or self._before_tool(call, session)
        if refused is not None:
            return self._finish(call, session, refused, duration_ms=0)

        started = time.monotonic()
        emit(self.events, session, "tool_started", tool_call_id=call.id, tool=call.name)
        result = self._after_tool(call, self._run(spec, args, call, session), session)
        result = self._offload(call, result, session)
        return self._finish(call, session, result, int((time.monotonic() - started) * 1000))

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
        decision = provider.request(ApprovalRequest(session.id, call, verdict.reason))
        record = {
            "tool_call_id": call.id,
            "tool": spec.name,
            "approved": decision.approved,
            "approver": decision.approver,
            "note": decision.note,
            "reason": verdict.reason,
        }
        session.approvals.append(record)
        emit(self.events, session, "approval_resolved", **record)
        if decision.approved:
            return None
        return ToolResult.failure(
            "approval_rejected",
            f"人工批准未通过（{decision.approver}）：{decision.note or '拒绝'}",
            retryable=False,
        )

    def _run(
        self, spec: ToolSpec, args: BaseModel, call: ToolCall, session: Session
    ) -> ToolResult:
        """第 6 步。超时后不再等待结果（线程无法强杀，只读查询在后台结束即可）。"""
        ctx = ToolContext(session=session, config=self.config, events=self.events,
                          artifacts=self.artifacts, call=call)  # fmt: skip
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            result = pool.submit(spec.handler, args, ctx).result(timeout=spec.timeout_s)
        except FutureTimeout:
            return ToolResult.failure(
                "timeout", f"工具执行超过 {spec.timeout_s:g} 秒", retryable=False
            )
        except Exception as exc:  # noqa: BLE001 —— 任何工具异常都要转成结构化错误
            return ToolResult.failure("tool_error", f"{type(exc).__name__}: {exc}", retryable=False)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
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
