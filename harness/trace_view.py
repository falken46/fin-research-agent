"""把 trace 渲染成可读的时间线（cli.py trace）。docs/architecture.md §5.10。

按事件顺序列出：问题、每轮模型调用、工具调用与参数、权限决定与人工批准、执行的 SQL 与参数、
快照指纹、产物、计划变化、历史压缩、子 Agent（缩进显示）和最终回答。只读 trace 文件。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harness.planning import MARKERS
from harness.planning import render as render_plan

MAX_ARGS_CHARS = 300
MAX_TEXT_CHARS = 2000
CHILD_PREFIX = "  │ "


def load_events(path: Path) -> list[dict[str, Any]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def clip(value: Any, limit: int = MAX_ARGS_CHARS) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else f"{text[:limit]}…（共 {len(text)} 字符）"


def usage_text(usage: dict[str, Any]) -> str:
    return (
        f"输入 {usage.get('prompt_tokens', 0)}（缓存命中 {usage.get('cache_hit_tokens', 0)}）"
        f"输出 {usage.get('completion_tokens', 0)}"
    )


def _tool_finished(p: dict[str, Any]) -> list[str]:
    if p.get("ok"):
        return [f"    ✓ 成功（{p.get('duration_ms', 0)} ms）"]
    message = json.loads(p["content"])["error"]["message"] if p.get("content") else ""
    return [f"    ✗ {p.get('error_code')}：{clip(message)}"]


def _proposed(p: dict[str, Any]) -> list[str]:
    """沙箱代码完整列出（审计要能看到到底跑了什么），其余工具的参数截断显示。"""
    if p.get("tool") == "run_python":
        try:
            args = json.loads(p.get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}
        if isinstance(args, dict) and isinstance(args.get("code"), str):
            head = f"  ▶ run_python 输入 {args.get('inputs', [])}，代码："
            return [head, *[f"      {line}" for line in args["code"].splitlines()]]
    return [f"  ▶ {p.get('tool')} {clip(p.get('arguments', ''))}"]


def _compaction(p: dict[str, Any]) -> list[str]:
    if not p.get("ok"):
        return [f"[压缩放弃] {'；'.join(p.get('problems', []))}"]
    return [
        f"[压缩] 估算 {p.get('before_tokens')} → {p.get('after_tokens')} token"
        f"｜摘要 {p.get('summarized_messages')} 条、保留 {p.get('kept_messages')} 条"
        f"｜产物 {', '.join(p.get('artifacts') or []) or '无'}"
    ]


def describe(event: dict[str, Any]) -> list[str]:
    """一个事件对应的若干行；不需要展示的事件返回空列表。"""
    p, kind, child = event["payload"], event["type"], bool(event.get("parent_session_id"))
    if kind in {"resume_decision", "resume_result"}:
        label = "恢复判断" if kind == "resume_decision" else "恢复结果"
        return [
            f"[{label}] {p['phase']} → {p.get('result') or p['action']} "
            f"（{p['reason']}，剩余 {p['remaining_tokens']} token）"
        ]
    if kind == "tool_reconciled":
        return [f"  [核对] {p['tool']} {p['decision']}（无重放）"]
    if kind == "session_start":
        if child:
            return []  # 主会话的 subagent_started 已写明任务与工具
        return [
            f"══ 会话 {event['session_id']}｜profile {p.get('profile')}"
            f"｜快照 {p.get('snapshot_sha') or '未知'}｜prompt {p.get('prompt_version') or '未知'}",
            f"问题：{p.get('question')}",
        ]
    if kind == "model_response":
        calls = p.get("tool_calls") or []
        action = f"调用 {', '.join(calls)}" if calls else "给出回答"
        usage = usage_text(p.get("usage", {}))
        return [f"[第 {event['turn']} 轮] {p.get('model')}｜{usage} → {action}"]
    if kind == "tool_call_proposed":
        return _proposed(p)
    if kind == "tool_finished":
        return _tool_finished(p)
    if kind == "compaction":
        return _compaction(p)
    if kind == "sql_executed":
        return [
            f"    SQL：{p.get('sql')}",
            f"    参数：{clip(p.get('params'))}｜{p.get('rows')} 行｜快照 {p.get('snapshot_sha')}",
        ]
    if kind == "approval_resolved":
        verdict = "通过" if p.get("approved") else "拒绝"
        note = f"｜{p['note']}" if p.get("note") else ""
        return [f"    批准结果：{verdict}｜{p.get('approver')}{note}"]
    if kind == "hook_result":
        if p.get("action") == "continue":  # 放行：只有带说明的（如数字溯源）才显示
            return [f"  回答检查：{p['message']}"] if p.get("message") else []
        return [f"    检查点 {p.get('stage')}：{p.get('action')}｜{p.get('message') or ''}"]
    if kind == "subagent_started":
        return [
            f"  ┌ 子 Agent {p.get('child_session_id')}｜工具 {', '.join(p.get('tools', []))}",
            f"{CHILD_PREFIX}任务：{clip(p.get('task', ''))}",
        ]
    if kind == "subagent_finished":
        artifacts = ", ".join(p.get("artifact_ids") or []) or "无"
        child_id, reason = p.get("child_session_id"), p.get("stop_reason")
        return [f"  └ 子 Agent {child_id} 结束：{reason}｜产物 {artifacts}"]
    if kind == "final_answer":
        label = "结论：" if child else "回答："
        return [label, *clip(p.get("text", ""), MAX_TEXT_CHARS).splitlines()]
    if kind == "session_end":
        if child:
            return []  # 主会话的 subagent_finished 已写明停止原因
        return [f"══ 结束：{p.get('stop_reason')}｜累计 {usage_text(p.get('usage', {}))}"]
    simple = {
        "arg_validation_failed": lambda: f"    参数错误：{p.get('message')}",
        "policy_decision": lambda: f"    权限：{p.get('decision')}（{p.get('reason')}）",
        "approval_requested": lambda: f"    请求人工批准：{p.get('reason')}",
        "skill_loaded": lambda: f"    加载口径手册：{p.get('skill')}",
        "artifact_created": lambda: f"    外置为产物 {p.get('artifact_id')}（{p.get('rows')} 行）",
        "report_exported": lambda: f"    导出：{p.get('path')}",
        "sandbox_executed": lambda: (
            f"    沙箱：退出码 {p.get('exit_code')}｜{p.get('duration_ms')} ms"
            f"｜输出产物 {', '.join(p.get('artifact_ids') or []) or '无'}"
            + (f"｜拒绝登记：{p['rejected']}" if p.get("rejected") else "")
        ),
        "error": lambda: f"  错误（{p.get('source')}）：{clip(p.get('message', ''))}",
    }
    return [simple[kind]()] if kind in simple else []  # model_request、tool_started 不展示


def plan_lines(previous: list[dict[str, str]] | None, plan: list[dict[str, str]]) -> list[str]:
    """第一次写计划时完整列出；之后只列有变化的条目与完成进度。"""
    if previous is None:
        return ["    计划："] + [f"      {line}" for line in render_plan(plan).splitlines()]
    done = sum(item["status"] == "completed" for item in plan)
    changed = [item for item in plan if item not in previous]
    return [
        f"    计划：{MARKERS[item['status']]} #{item['id']}: {item['text']}" for item in changed
    ] + [f"      （已完成 {done}/{len(plan)}）"]


def render(events: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    plans: dict[str, list[dict[str, str]]] = {}  # 各会话上一次的计划，用来只显示变化
    for event in events:
        prefix = CHILD_PREFIX if event.get("parent_session_id") else ""
        if event["type"] == "plan_updated":
            plan = event["payload"]["plan"]
            described = plan_lines(plans.get(event["session_id"]), plan)
            plans[event["session_id"]] = plan
        else:
            described = describe(event)
        lines += [prefix + line for line in described]
    return "\n".join(lines)
