"""命令行入口。

    uv run python cli.py ask "贵州茅台 2023 年的加权平均净资产收益率是多少？"
    uv run python cli.py trace <session_id>
    uv run python cli.py trace runs/demo/q3_valuation_percentile.trace.jsonl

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
from harness.config import load_pricing
from harness.contracts import Usage
from harness.events import JsonlTrace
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


def ask(question: str, profile: str) -> int:
    bundle = build(
        profile, approval=CliApproval(), guards=("final_check", "return_promise", "number_trace")
    )
    session = new_session(bundle)
    result = bundle.agent.run(session, question)

    print(result.answer if result.succeeded else f"（未完成：{result.stop_reason}）")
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


def trace(target: str, runtime: Path) -> int:
    """target 是会话编号，或一个 trace 文件路径（如 runs/ 下留档的 .jsonl）。"""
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
    trace_parser = commands.add_parser("trace", help="按时间线回放一次会话")
    trace_parser.add_argument("session_id", help="会话编号，或 trace 文件路径（.jsonl）")
    trace_parser.add_argument("--runtime", type=Path, default=RUNTIME_DIR)
    args = parser.parse_args(argv)
    if args.command == "trace":
        return trace(args.session_id, args.runtime)
    return ask(args.question, args.profile)


if __name__ == "__main__":
    raise SystemExit(main())
