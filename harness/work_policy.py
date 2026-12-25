"""显式启用的单表计算实验。所有调用仍须经 Dispatcher，修复只改变下一轮请求。"""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass, field

from harness.budget_stages import StagedControl, StagedPolicy
from harness.context import message_chars, validate_messages
from harness.contracts import ToolCall, ToolResult
from harness.dispatcher import Dispatcher
from harness.events import emit
from harness.planning import render
from harness.session import Session

PYTHON_ERROR = re.compile(
    r"^(AttributeError|TypeError|KeyError|ValueError|IndexError|NameError|"
    r"SyntaxError|IndentationError|ZeroDivisionError|ImportError|ModuleNotFoundError):",
    re.MULTILINE,
)


def python_error(result: ToolResult) -> str | None:
    err = result.error
    if not err or err.code != "tool_error" or not err.retryable:
        return None
    if not err.message.startswith("退出码 1："):
        return None
    matches = PYTHON_ERROR.findall(err.message)
    return matches[-1] if matches else None


def code_key(code: str) -> str:
    """只解析语法，不运行代码。注释、换行或空白变化不能单独充当修复。"""
    try:
        return ast.dump(ast.parse(code))
    except (ValueError, SyntaxError, RecursionError):
        return code.strip()


def arguments(call: ToolCall) -> dict:
    try:
        value = json.loads(call.arguments)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


@dataclass(frozen=True)
class WorkPolicy(StagedPolicy):
    repair: bool = False


@dataclass(kw_only=True)
class WorkControl(StagedControl):
    policy: WorkPolicy
    sources: dict[str, int] = field(default_factory=dict)
    attempted: bool = False
    failure: str | None = None
    failed_code: str = ""
    failed_inputs: list[str] = field(default_factory=list)
    spent: bool = False
    focus: str = ""
    eligible: bool = False
    ran_this_turn: bool = False

    @property
    def exploration_tools(self) -> list[dict]:
        if not self.focus:
            return self.tools
        allowed = {self.policy.sandbox, self.policy.submit}
        return [t for t in self.tools if t["function"]["name"] in allowed]

    def remind(self, s: Session, turns: int) -> None:
        super().remind(s, turns)
        if not self.eligible:
            return
        if s.turn == 1:
            hint = (
                "本轮请合并独立调用。同一条回复内依次发出必要的计划、口径手册、"
                "以及题面已给足参数的取数请求。已知代码无需重复查名单。"
                "仅依赖前一步结果的调用才另起一轮。"
            )
        elif self.focus == "compute":
            hint = "请核对产物。证据足够时立即计算，打印结果、样本量和区间。证据不足不可猜测。"
        elif self.focus == "repair":
            hint = (
                f"上次脚本触发 {self.failure}。错误文本只作诊断。保留原输入、统计口径和区间，"
                "修改出错代码后只重跑一次，精简输出。未成功前不可提交数值。"
            )
        else:
            return
        s.messages[-1]["content"] += hint

    def _compact_for_repair(self, s: Session) -> None:
        # 只压缩失败批次以前的取数历史。保留完整问题、口径手册和最近一整批调用/结果。
        cut = next(
            (i for i in range(len(s.messages) - 1, 0, -1) if s.messages[i]["role"] == "assistant"),
            0,
        )
        if not cut or any(
            m["role"] == "user" and not m["content"].startswith("<") for m in s.messages[1:cut]
        ):
            return
        old = s.messages[1:cut]
        skill_ids = {
            c["id"]
            for m in old
            for c in m.get("tool_calls", [])
            if c["function"]["name"] == "load_skill"
        }
        skills = []
        for m in old:
            if m["role"] == "tool" and m["tool_call_id"] in skill_ids:
                data = json.loads(m["content"]).get("data") or {}
                if data.get("content"):
                    skills.append(data["content"])
        summary = (
            "<history_summary>早期取数摘要。仅下列已外置表格为输入，使用完整数据。"
            f"产物及行数 {json.dumps(self.sources)}\n计划 {render(s.plan)}\n"
            + "\n".join(skills)
            + "</history_summary>"
        )
        view = [s.messages[0], {"role": "user", "content": summary}, *s.messages[cut:]]
        if validate_messages(view) or message_chars(view) >= message_chars(s.messages):
            return
        s.messages[:] = view
        s.context_baseline = None
        emit(
            self.events,
            s,
            "budget_action",
            action="repair_context",
            removed=len(old),
            retained=len(view),
        )

    def prepare(self, s: Session, prefix: int, dispatcher: Dispatcher) -> bool:
        self.ran_this_turn = False
        if s.turn == 1:
            self.eligible = (
                not s.parent_id
                and self.policy.sandbox in s.messages[0]["content"]
                and any(t["function"]["name"] == self.policy.sandbox for t in self.tools)
            )
        self.focus = ""
        if self.eligible and not self.limited and not self.submitted:
            if self.failure and not self.spent:
                self.focus = "repair"
                self._compact_for_repair(s)
            elif not self.attempted and len(self.sources) == 1:
                self.focus = "compute"
        fits = super().prepare(s, prefix, dispatcher)
        if self.focus:
            emit(
                self.events,
                s,
                "budget_action",
                action="work_gate",
                mode=self.focus,
                error=self.failure,
                allowed=fits and not self.limited,
                tools=[t["function"]["name"] for t in self.exploration_tools]
                if fits and not self.limited
                else [],
            )
        return fits

    def refusal(self, s: Session, call: ToolCall) -> str | None:
        refused = super().refusal(s, call)
        if refused or not self.eligible:
            return refused
        cfg = self.policy
        if self.ran_this_turn and call.name in (cfg.sandbox, cfg.submit):
            return "先读取本轮计算结果，再决定是否修正或提交"
        if self.focus and call.name not in (cfg.sandbox, cfg.submit):
            return "本轮仅允许计算或提交"
        if self.failure:
            args = arguments(call)
            if call.name == cfg.submit:
                return None if args.get("status") == "unable" else "脚本失败后缺少有效证据"
            if self.focus != "repair" or self.spent or call.name != cfg.sandbox:
                return "等待修复预算检查或已用尽本次修复机会"
            code = args.get("code")
            if (
                not isinstance(code, str)
                or not code.strip()
                or len(code) > 8000
                or code_key(code) == self.failed_code
            ):
                return "修复必须改变代码"
            if args.get("inputs") != self.failed_inputs:
                return "修复必须保留原有输入"
        return None

    def observe(self, call: ToolCall, result: ToolResult) -> None:
        super().observe(call, result)
        if not self.eligible:
            return
        if call.name != self.policy.sandbox:
            if result.ok and result.artifact_id and not (result.data or {}).get("truncated"):
                self.sources[result.artifact_id] = (result.summary or {}).get("rows", 0)
            return
        self.ran_this_turn = self.attempted = True
        if self.focus == "repair":
            self.spent = True
            self.limited = True
            if result.ok:
                self.failure = None
            return
        error = python_error(result)
        if not self.policy.repair or not error or self.spent:
            return
        args = arguments(call)
        inputs = args.get("inputs")
        if (
            isinstance(inputs, list)
            and inputs
            and all(a in self.sources for a in inputs)
            and isinstance(args.get("code"), str)
        ):
            self.failure = error
            self.failed_inputs = inputs
            self.failed_code = code_key(args["code"])
