"""命令行入口。

    uv run python cli.py ask "贵州茅台 2023 年的加权平均净资产收益率是多少？"
    uv run python cli.py resume <session_id> --inspect
    uv run python cli.py resume <session_id>
    uv run python cli.py resume <session_id> --request-approval
    uv run python cli.py trace <session_id>
    uv run python cli.py trace runtime/demo/synthetic.trace.jsonl

迁移说明：mini-claude-code 的终端对话循环只在终端打印工具名与结果前 200 字符，已移除；
现在每次运行都写完整 trace，trace 命令按时间线回放。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

from domain.assembly import RUNTIME_DIR, build, new_session
from harness.approval import CliApproval
from harness.checkpoint import CheckpointError
from harness.config import load_pricing
from harness.contracts import Usage
from harness.events import JsonlTrace
from harness.resume import runtime_key
from harness.session import SessionStore
from harness.trace_view import load_events, render


def estimate_cost(trace_path: Path) -> tuple[float, str] | None:
    """按 trace 里每次模型调用的实际模型名与发生时刻折算成本（空闲 / 高峰分档）。

    包括主循环的模型响应与历史压缩时的摘要调用；子 Agent 的事件也在同一个文件里。
    """
    total, currency = 0.0, ""
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        event = json.loads(line)
        payload = event["payload"]
        if event["type"] == "model_response":
            model, raw_usage = payload["model"], payload["usage"]
        elif event["type"] == "compaction" and payload.get("summarizer_usage"):
            model, raw_usage = payload["summarizer_model"], payload["summarizer_usage"]
        else:
            continue
        pricing = load_pricing(model)
        if pricing is None:
            return None
        usage = Usage(**raw_usage)
        total += pricing.cost(usage, datetime.fromisoformat(event["ts"]))
        currency = pricing.currency
    return total, currency


def ask(
    question: str,
    profile: str,
    parallel_subagents: int = 1,
    *,
    guided_selection: bool = False,
    session_tokens: int | None = None,
) -> int:
    bundle = build(
        profile,
        parallel_subagents=parallel_subagents,
        guided_selection=guided_selection,
        approval=CliApproval(),
        guards=("final_check", "return_promise", "number_trace"),
    )
    session = new_session(bundle)
    if session_tokens is not None:
        if (
            type(session_tokens) is not int
            or not 1 <= session_tokens <= session.budget.max_session_tokens
        ):
            print(f"会话 token 上限应在 1 到 {session.budget.max_session_tokens} 之间")
            return 1
        session.budget.max_session_tokens = session_tokens
    print(f"会话 {session.id}", flush=True)
    result = bundle.agent.run(session, question)

    print(result.answer if result.succeeded else f"（未完成：{result.stop_reason}）")
    if result.stop_reason == "awaiting_approval":
        print(
            f"稍后重新查看参数并决定，请运行 python cli.py resume {session.id} --request-approval"
        )
    if result.stop_reason == "needs_review":
        print(f"请核对未决请求和账目，运行 python cli.py resume {session.id} --inspect")
    usage = session.usage
    trace_path = bundle.trace.path_of(session.id)
    checks = [e["payload"]["message"] for e in load_events(trace_path)
              if e["type"] == "hook_result" and e["payload"].get("message")]  # fmt: skip
    cost = estimate_cost(trace_path)
    print("\n---")
    print(f"会话 {session.id}｜停止原因 {result.stop_reason}｜轮数 {session.turn}"
          f"｜工具调用 {session.budget.used_tool_calls}")  # fmt: skip
    print(f"token：输入 {usage.prompt_tokens}（缓存命中 {usage.cache_hit_tokens}）"
          f"，输出 {usage.completion_tokens}")  # fmt: skip
    if cost:
        print(f"成本约 {cost[0]:.4f} {cost[1]}")
    for message in checks:
        print(message)
    print(f"trace：{trace_path}")
    return 0 if result.succeeded else 1


def resume(session_id: str, inspect: bool = False, request_approval: bool = False) -> int:
    """先读本机历史。仅在执行新步骤时才装配模型，不能指定新的预算或权限。"""
    try:
        store = SessionStore(RUNTIME_DIR / "sessions.db")
        session = store.load(session_id)
        saved = session.execution
        phase = saved.phase if saved else "untracked"
        action = saved.next_action if saved else "review"
        if saved and saved.phase == "tool_pending" and saved.operation_id and not saved.unresolved:
            action = "check_receipt"
        if saved and saved.family:
            group = saved.family
            action = (
                "resume_batch"
                if not saved.unresolved and not any(m.needs_review for m in group.members)
                else "review"
            )
            print(
                f"并发 {saved.parallelism}，子任务 {len(group.members)}，预留 {group.reserve} token"
            )
            for m in group.members:
                print(
                    f"{m.child_id}｜阶段 {m.phase}｜token {m.used_tokens}/{m.tokens}"
                    f"｜工具 {m.used_tools}/{m.tools}"
                )
        if saved and saved.child and not saved.unresolved:
            action = "resume_child"
            print(f"关联子会话 {saved.child.child_id}，仅从父会话接续")
        if session.parent_id or session.budget.parent or not (saved and saved.runtime_key):
            action = "review"
        left = session.budget.max_session_tokens - session.budget.used_tokens
        print(f"会话 {session.id}｜阶段 {phase}｜下一步 {action}｜剩余 {left} token")
        if inspect:
            return 0
        if request_approval and action != "await_approval":
            raise CheckpointError("当前操作不在等待审批，未执行")
        if action == "await_approval" and (not saved.operation_id or not request_approval):
            print(
                "待审批。使用 --request-approval 查看原参数并重新决定。"
                if saved.operation_id
                else "旧检查点缺少审批范围，请先核对。"
            )
            return 1
        if action == "review":
            print("需先核对，未重放请求。")
            return 1
        if action in ("done", "stop"):
            print(saved.final_answer if action == "done" else f"已停止（{session.stop_reason}）")
            return 0 if action == "done" else 1
        bundle = build(
            session.profile,
            parallel_subagents=saved.parallelism,
            guided_selection=True,
            runtime_dir=RUNTIME_DIR,
            approval=CliApproval(),
            guards=("final_check", "return_promise", "number_trace"),
        )
        if (
            session.snapshot_sha != bundle.snapshot_sha
            or session.prompt_version != bundle.prompt_version
            or session.enabled_tools != frozenset(bundle.profile.tools)
            or session.profile != bundle.profile.name
        ):
            raise CheckpointError("当前快照、提示版本或工具权限已变化")
        # 仅复原原有执行契约。普通模式的旧任务不引入单步投影。
        agent = bundle.agent
        if (
            runtime_key(agent, session, agent.registry.schemas(session.enabled_tools))
            != saved.runtime_key
        ):
            agent.step_request = None
        result = agent.resume(session_id, request_approval=request_approval)
    except (KeyError, CheckpointError, RuntimeError, FileNotFoundError) as exc:
        print(f"无法续跑（{exc}）")
        return 1
    print(result.answer if result.succeeded else f"未完成（{result.stop_reason}）")
    return 0 if result.succeeded else 1


def trace(target: str, runtime: Path) -> int:
    """target 是会话编号，或本地的 .jsonl 轨迹文件路径。"""
    as_file = Path(target)
    is_file = as_file.suffix == ".jsonl" and as_file.exists()
    path = as_file if is_file else JsonlTrace(runtime / "traces").path_of(target)
    if not path.exists():
        print(f"找不到 trace：{path}（子会话的事件记在主会话的 trace 里）")
        return 1
    print(render(load_events(path)))
    cost = estimate_cost(path)
    if cost:
        print(f"成本约 {cost[0]:.4f} {cost[1]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # Windows 终端默认编码下中文会乱码
    parser = argparse.ArgumentParser(prog="cli.py", description="投研数据分析 Agent")
    commands = parser.add_subparsers(dest="command", required=True)
    ask_parser = commands.add_parser("ask", help="提一个问题")
    ask_parser.add_argument("question")
    ask_parser.add_argument("--profile", default="constrained")
    ask_parser.add_argument(
        "--guided-selection", action="store_true", help="明确的逐步年报筛选只发送当前一步给子模型"
    )
    ask_parser.add_argument(
        "--session-tokens", type=int, help="为新会话降低 token 上限，不超过配置值"
    )
    ask_parser.add_argument(
        "--parallel-subagents",
        type=int,
        choices=range(1, 5),
        default=1,
        help="同轮独立子任务并发数，默认顺序执行",
    )
    resume_parser = commands.add_parser("resume", help="按保存的执行位置继续本机会话")
    resume_parser.add_argument("session_id")
    mode = resume_parser.add_mutually_exclusive_group()
    mode.add_argument("--inspect", action="store_true", help="只读状态，不运行任务")
    mode.add_argument(
        "--request-approval", action="store_true", help="重新显示待审批操作，仍需人工决定"
    )
    trace_parser = commands.add_parser("trace", help="按时间线回放一次会话")
    trace_parser.add_argument("session_id", help="会话编号，或 trace 文件路径（.jsonl）")
    trace_parser.add_argument("--runtime", type=Path, default=RUNTIME_DIR)
    args = parser.parse_args(argv)
    if args.command == "resume":
        return resume(args.session_id, args.inspect, args.request_approval)
    if args.command == "trace":
        return trace(args.session_id, args.runtime)
    return ask(
        args.question,
        args.profile,
        args.parallel_subagents,
        guided_selection=args.guided_selection,
        session_tokens=args.session_tokens,
    )


if __name__ == "__main__":
    raise SystemExit(main())
