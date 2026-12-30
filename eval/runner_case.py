"""单道评测题的真实 Agent 执行与 trace 采集。"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from domain.assembly import Bundle, build, new_session, short_sha
from domain.sandbox import Runner
from eval.tools_eval import register_eval_tools
from harness.budget_policy import BudgetPolicy
from harness.budget_probe import BudgetProbe
from harness.config import load_pricing
from harness.model import ChatModel
from harness.session import Budget, Session, SessionStore

EVAL_INSTRUCTION = """
评测模式：完成分析后必须调用 submit_answer 提交一次结构化答案。
数值必须写明单位；列表只放股票代码。指标不适用时提交 not_applicable；
确实无法回答时提交 unable 并在 explanation 说明原因。提交后结束本题。
""".strip()


def load_trace(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def replay_session(
    store: SessionStore, session_id: str, cap: int, trace: list[dict[str, Any]]
) -> Session:
    """仅供旧版单题分支实验。沿用批次上限和轨迹，调用方再对齐分叉时的用量。"""
    history = store.history(session_id)
    if (
        history.parent_id is not None
        or not trace
        or trace[0]["session_id"] != session_id
        or any((e.get("parent_session_id") or e["session_id"]) != session_id for e in trace)
    ):
        raise ValueError("回放记录与主会话不匹配")
    budget = Budget(
        max_session_tokens=cap,
        used_tokens=history.usage.prompt_tokens + history.usage.completion_tokens,
        used_tool_calls=sum(e["type"] == "tool_finished" for e in trace),
    )
    return Session(**vars(history), budget=budget)


def trace_cost(trace: list[dict[str, Any]]) -> tuple[float | None, str | None]:
    total, currency = 0.0, None
    for event in trace:
        payload = event.get("payload", {})
        if event.get("type") == "model_response":
            model, usage = payload.get("model"), payload.get("usage")
        elif event.get("type") == "compaction" and payload.get("summarizer_usage"):
            model, usage = payload.get("summarizer_model"), payload.get("summarizer_usage")
        else:
            continue
        pricing = load_pricing(str(model))
        if pricing is None or not isinstance(usage, dict):
            return None, None
        from harness.contracts import Usage

        total += pricing.cost(Usage(**usage), datetime.fromisoformat(event["ts"]))
        currency = pricing.currency
    return total, currency


class AgentExecutor:
    """按 profile / repeat 复用 Bundle；题与题之间只共享模型客户端和磁盘设施。"""

    def __init__(
        self,
        model: ChatModel,
        eval_database: Path,
        *,
        budget_probe: BudgetProbe | None = None,
        policy: BudgetPolicy | None = None,
        token_cap: int | None = None,
        sandbox_runner: Runner | None = None,
    ) -> None:
        self.budget_probe = budget_probe
        self.policy = policy
        self.token_cap = token_cap
        self.sandbox_runner = sandbox_runner
        self.model = model
        self.eval_database = eval_database
        self._bundles: dict[tuple[str, int], Bundle] = {}

    def _bundle(self, profile: str, repeat: int, runtime_dir: Path) -> Bundle:
        key = (profile, repeat)
        if key in self._bundles:
            return self._bundles[key]
        bundle = build(
            profile,
            model=self.model,
            runtime_dir=runtime_dir,
            guards=("number_trace", "return_promise") if self.policy else (),
            sandbox_runner=self.sandbox_runner,
        )
        bundle.agent.budget_probe = self.budget_probe
        bundle.agent.budget_policy = self.policy
        register_eval_tools(bundle.agent.registry)
        bundle.agent.system_prompt = f"{bundle.agent.system_prompt}\n\n{EVAL_INSTRUCTION}"
        bundle.prompt_version = short_sha(bundle.agent.system_prompt)
        bundle.agent.dispatcher.config["database"] = self.eval_database
        bundle.agent.dispatcher.config["submissions"] = {}
        self._bundles[key] = bundle
        return bundle

    def run(
        self,
        profile: str,
        repeat: int,
        item: dict[str, Any],
        runtime_dir: Path,
    ) -> dict[str, Any]:
        bundle = self._bundle(profile, repeat, runtime_dir)
        session = new_session(bundle)
        if self.token_cap is not None:
            session.budget.max_session_tokens = self.token_cap
        session.enabled_tools = frozenset((*session.enabled_tools, "submit_answer"))
        started = time.perf_counter()
        result = bundle.agent.run(session, item["question"])
        duration_ms = round((time.perf_counter() - started) * 1000)
        trace = load_trace(bundle.trace.path_of(session.id))
        submissions = bundle.agent.dispatcher.config["submissions"]
        cost, currency = trace_cost(trace)
        responses = [event.get("payload", {}) for event in trace
                     if event.get("type") == "model_response"]  # fmt: skip
        return {
            "session_id": session.id,
            "stop_reason": result.stop_reason,
            "answer": result.answer,
            "submission": submissions.get(session.id),
            "usage": asdict(session.usage),
            "turns": session.turn,
            "tool_calls": session.budget.used_tool_calls,
            "duration_ms": duration_ms,
            "prompt_version": bundle.prompt_version,
            "snapshot_sha": bundle.snapshot_sha,
            "cost": cost,
            "currency": currency,
            "response_models": sorted({str(p.get("model")) for p in responses if p.get("model")}),
            "system_fingerprints": sorted(
                {str(p.get("system_fingerprint")) for p in responses if p.get("system_fingerprint")}
            ),
            "trace": trace,
        }
