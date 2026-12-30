"""同一条回复中的独立派生。只在显式开启且整轮都能安全派生时接管。"""

from __future__ import annotations

import hashlib
import sqlite3
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import replace
from time import monotonic
from typing import TYPE_CHECKING

from harness import resume as recovery
from harness.approval import AutoDeny
from harness.checkpoint import CheckpointError
from harness.context import ContextManager, collect_artifacts, estimate_tokens
from harness.contracts import RunResult
from harness.events import emit
from harness.execution import Execution
from harness.family_state import shares
from harness.family_store import FamilyStore, HaltBatch, member
from harness.session import Budget, Session
from harness.subagent import SUBAGENT_MAX_TURNS, SpawnSubagentArgs, _child_result, child_tools

if TYPE_CHECKING:
    from harness.contracts import ToolCall
    from harness.loop import Agent
    from harness.progress import LoopProgress


def candidates(agent: Agent, parent: Session, calls: tuple[ToolCall, ...]):
    d = agent.dispatcher
    spec = agent.registry.get("spawn_subagent")
    if (
        agent.parallel_subagents < 2
        or not agent.store
        or parent.parent_id
        or parent.budget.parent
        or agent.budget_policy
        or len(calls) < 2
        or any(c.name != "spawn_subagent" for c in calls)
        or not spec
        or not spec.child_prompt
        or spec.risk != "meta"
        or spec.args_model is not SpawnSubagentArgs
        or spec.name not in parent.enabled_tools
        or parent.execution.unresolved
        or parent.execution.completed_tools
        or (d.hooks and (d.hooks.before_tool or d.hooks.after_tool))
        or (d.policy and d.policy.evaluate(spec.name, spec.risk).decision != "allow")
    ):
        return None
    jobs = []
    for c in calls:
        try:
            args = SpawnSubagentArgs.model_validate_json(c.arguments)
            enabled = child_tools(parent.enabled_tools, args.tools, agent.registry)
        except ValueError:
            return None
        jobs.append((args.task, enabled))
    return jobs


def runner_for(agent: Agent, group: FamilyStore, prompt: str) -> Agent:
    # 不在子会话后台发出未计入独占额度的摘要请求。
    context = ContextManager(events=agent.events) if agent.context else None
    # 各子任务的 context_baseline 和历史只保存在各自的 Session 中。
    return replace(
        agent,
        system_prompt=prompt,
        dispatcher=agent.dispatcher.with_approval(AutoDeny()),
        context=context,
        parallel_subagents=1,
        _family=group,
    )


def _child_turns(runner: Agent) -> int:
    return SUBAGENT_MAX_TURNS + int(runner.retry_mixed_step and runner.step_request is not None)


def _prepare(runner, group, ids, calls, jobs, prefix_chars):
    parent = group.parent
    count = len(ids)
    budget = parent.budget
    tokens = budget.max_session_tokens - budget.used_tokens
    tools = budget.max_tool_calls - budget.used_tool_calls
    # 给父回复留下工具位、每份结果的基本空间和 512 个输出 token，合并后再估。
    prompt = estimate_tokens(parent, prefix_chars)
    original = max((tokens + 4) // 5, prompt + 128 * count + 512)
    reserve = original
    if (
        runner.adjust_parent_reserve
        and len(parent.messages) == 2
        and runner.can_close_locally(parent)
    ):
        # 成功时直接核对原始回执，缺证时安全停止，均不需要付费的父摘要。
        # 保留每个成员的基本交接空间和 512 的余量，不动已计入的用量。
        default = reserve
        reserve = min(default, 128 * count + 512)
        emit(
            runner.events,
            parent,
            "budget_action",
            action="parent_reserve",
            original=default,
            reserve=reserve,
            remaining=tokens,
            members=count,
        )
    if tokens - reserve < count or tools - 1 - count < count:
        return None
    quotas = shares(tokens - reserve, count)
    emit(
        runner.events,
        parent,
        "budget_action",
        action="allocation",
        prefix_chars=prefix_chars,
        prompt=prompt,
        remaining=tokens,
        original=original,
        reserve=reserve,
        members=count,
        quotas=list(quotas),
    )
    tool_caps = shares(tools - 1 - count, count)
    children = []
    for i, (task, enabled) in enumerate(jobs):
        c = Session(
            id=ids[i],
            profile=parent.profile,
            parent_id=parent.id,
            enabled_tools=enabled,
            snapshot_sha=parent.snapshot_sha,
            prompt_version=hashlib.sha256(runner.system_prompt.encode()).hexdigest()[:12],
            budget=Budget(
                max_turns=_child_turns(runner),
                max_session_tokens=quotas[i],
                max_tool_calls=tool_caps[i],
                context_budget_tokens=budget.context_budget_tokens,
            ),
        )
        c.append_user(task)
        schemas = runner.registry.schemas(enabled)
        c.execution = Execution(
            phase="ready", turn=0, runtime_key=recovery.runtime_key(runner, c, schemas)
        )
        children.append(c)
    group.begin(children, calls, reserve)
    return children


def _reload(runner, group, calls, jobs):
    parent = group.parent
    group.validate(calls)
    children = []
    for item, (task, enabled) in zip(parent.execution.family.members, jobs, strict=True):
        c = group.store.load(item.child_id, expected_digest=item.digest)
        if (
            c.parent_id != parent.id
            or c.enabled_tools != enabled
            or c.profile != parent.profile
            or c.snapshot_sha != parent.snapshot_sha
            or c.budget.max_turns != _child_turns(runner)
            or c.budget.context_budget_tokens != parent.budget.context_budget_tokens
            or member(c, item.digest) != item
            or c.execution.runtime_key
            != recovery.runtime_key(runner, c, runner.registry.schemas(enabled))
            or (c.turn == 0 and c.messages != [{"role": "user", "content": task}])
        ):
            raise CheckpointError("并发子任务的范围或进度不一致")
        recovery.sync_trace(runner.events, c)
        children.append(c)
        if item.unsafe or c.execution.next_action in {"review", "await_approval"}:
            group.halt()
    return children


def _worker(runner, child, task, resuming):
    state = child.execution
    group = runner._family
    if group.halted.is_set():
        return None
    try:
        if state.phase in ("completed", "stopped"):
            return RunResult(child.id, child.stop_reason, state.final_answer)
        if state.turn == 0 and child.event_seq == 0:
            emit(
                runner.events,
                child,
                "session_start",
                profile=child.profile,
                question=task,
                tools=sorted(child.enabled_tools),
                snapshot_sha=child.snapshot_sha,
                prompt_version=child.prompt_version,
            )
        if resuming:
            recovery.record(runner.events, child, state.next_action, "checkpoint")
        result = runner._drive(child, None, False)
        if resuming:
            recovery.record(
                runner.events, child, state.next_action, "checkpoint", result=result.stop_reason
            )
        if result.stop_reason in ("needs_review", "awaiting_approval"):
            group.halt()
        return result
    except HaltBatch:
        return None
    except BaseException:
        group.halt()
        raise


def dispatch(
    agent: Agent,
    parent: Session,
    progress: LoopProgress,
    calls: tuple[ToolCall, ...],
    prefix_chars: int,
) -> str | None:
    saved = parent.execution.family
    jobs = candidates(agent, parent, calls)
    if jobs is None:
        if saved:
            raise CheckpointError("原派生批次不能降级为重新执行")
        return None
    spec = agent.registry.get("spawn_subagent")
    group = FamilyStore(agent.store, parent)
    runner = runner_for(agent, group, spec.child_prompt)
    ids = (
        [m.child_id for m in saved.members]
        if saved
        else [f"{parent.id}-sub{parent.subagents_spawned + i + 1}" for i in range(len(jobs))]
    )
    if saved:
        group.validate(calls)
    with ExitStack() as locks:
        for sid in sorted(ids):
            locks.enter_context(agent.store.exclusive(sid))
        started = monotonic()
        try:
            if saved:
                children = _reload(runner, group, calls, jobs)
                if group.halted.is_set():
                    return "needs_review"
            else:
                children = _prepare(runner, group, ids, calls, jobs, prefix_chars)
                if not children:
                    return "budget_exceeded"
                for call, child, (task, enabled) in zip(calls, children, jobs, strict=True):
                    emit(
                        agent.events,
                        parent,
                        "tool_call_proposed",
                        tool_call_id=call.id,
                        tool=call.name,
                        arguments=call.arguments,
                    )
                    if agent.dispatcher.policy:
                        verdict = agent.dispatcher.policy.evaluate(spec.name, spec.risk)
                        if verdict.decision != "allow":
                            raise CheckpointError("派生权限已变化")
                        emit(
                            agent.events,
                            parent,
                            "policy_decision",
                            tool_call_id=call.id,
                            tool=call.name,
                            decision=verdict.decision,
                            risk=spec.risk,
                            reason=verdict.reason,
                        )
                    emit(agent.events, parent, "tool_started", tool_call_id=call.id, tool=call.name)
                    emit(
                        agent.events,
                        parent,
                        "subagent_started",
                        child_session_id=child.id,
                        task=task,
                        tools=sorted(enabled),
                        quota_tokens=child.budget.max_session_tokens,
                        quota_tools=child.budget.max_tool_calls,
                    )
        except (KeyError, ValueError, sqlite3.Error) as exc:
            raise CheckpointError("无法确认全部并发子会话") from exc
        with ThreadPoolExecutor(
            max_workers=agent.parallel_subagents, thread_name_prefix="fin-child"
        ) as pool:
            pending = [
                pool.submit(_worker, runner, c, job[0], bool(saved))
                for c, job in zip(children, jobs, strict=True)
            ]
            _, remaining = wait(pending, timeout=spec.timeout_s)
            if remaining:
                group.halt()
                for fut in remaining:
                    fut.cancel()
        results = [f.result() for f in pending if not f.cancelled()]
        if group.halted.is_set() or any(r is None for r in results):
            return "needs_review"
        group.validate(calls)
        pairs = list(zip(children, results, strict=True))
        if any(c.execution.phase not in ("completed", "stopped") for c, _ in pairs):
            return "needs_review"
        messages = [_child_result(c, r) for c, r in pairs]
        for call, message in zip(calls, messages, strict=True):
            parent.append_tool(call.id, message)
        parent.invalid_streaks[spec.name] = 0
        progress.completed_tools += len(calls)
        # 所有返回值一次提交，不能恢复到只合并了前几个子任务的状态。
        progress.save("tools_done")
        for call, (child, result), message in zip(calls, pairs, messages, strict=True):
            emit(
                agent.events,
                parent,
                "subagent_finished",
                child_session_id=child.id,
                stop_reason=result.stop_reason,
                artifact_ids=collect_artifacts(child.messages),
            )
            # 包含排队及等待同批结果的本次执行时间，同批各项的耗时重叠。
            agent.dispatcher._finish(call, parent, message, int((monotonic() - started) * 1000))
        return "tools_done"
