"""E3.2 特定按日计算题的输入就绪检查。只读会话工具回执，不读取评测答案。"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from harness.budget_stages import StagedControl, StagedPolicy
from harness.context import message_chars, validate_messages
from harness.events import emit
from harness.planning import render
from harness.work_policy import arguments


@dataclass(frozen=True)
class ReadyPolicy(StagedPolicy):
    family: str = "join"

    def __post_init__(self):
        super().__post_init__()
        if self.family not in ("pb", "join") or self.arm != "C":
            raise ValueError("only C for supported daily series")

    def control(self, *, events, tools):
        return ReadyControl(policy=self, events=events, tools=tools)


@dataclass(kw_only=True)
class ReadyControl(StagedControl):
    policy: ReadyPolicy
    target: tuple[str, str, str] | None = None
    tables: dict[str, dict] = field(default_factory=dict)
    skills: list[str] = field(default_factory=list)
    stage: str = "fetch"
    ran: bool = False
    computed: bool = False
    compacted: bool = False

    @property
    def required(self):
        fields = {"query_valuation": "pb"}
        if self.policy.family == "join":
            fields["query_prices"] = "close_hfq"
        return fields

    @property
    def ready(self):
        return self.tables.keys() == self.required.keys()

    @property
    def exploration_tools(self):
        allowed = {self.policy.submit}
        if self.stage == "fetch":
            allowed.update(set(self.required) - set(self.tables))
            allowed.update({"todo_write", "load_skill"})
        elif self.stage == "compute":
            allowed.add(self.policy.sandbox)
        return [t for t in self.tools if t["function"]["name"] in allowed]

    def remind(self, s, turns):
        super().remind(s, turns)
        if self.stage == "fetch":
            missing = {q: v for q, v in self.required.items() if q not in self.tables}
            prompt = (
                "本轮把必要的计划、口径手册和所有独立查询一起发出，直接使用题中代码和完整区间。"
                f"需获取工具和字段 {json.dumps(missing)}。不要提前提交。"
            )
        elif self.stage == "compute":
            prompt = (
                "本轮只用 run_python 读取上列全部产物的完整表，一次完成题目要求的计算，"
                "打印有效样本数、分子、分母、两位百分数及区间。等工具回执后再提交。"
            )
        else:
            prompt = "本轮立即提交结果，不再更新计划或取数。"
        s.messages[-1]["content"] += prompt

    def _evidence(self, s):
        # 只在本轮计算所需的表都齐全时收起取数历史。完整原表和事件保留在原位置。
        if self.compacted or any(
            m["role"] == "user" and not m["content"].startswith("<") for m in s.messages[1:]
        ):
            return
        bundle = dict(plan=render(s.plan), tables=self.tables, skills=self.skills)
        content = (
            "<history_summary>以下是本次已成功取到的完整输入。字段表仅描述数据，"
            "按原问题使用全部行。沙箱内路径 /input/<artifact_id>.parquet。\n"
            + json.dumps(bundle, ensure_ascii=False)
            + "</history_summary>"
        )
        view = [s.messages[0], dict(role="user", content=content)]
        if validate_messages(view) or message_chars(view) >= message_chars(s.messages):
            return
        before = message_chars(s.messages)
        s.messages[:] = view
        s.context_baseline = None
        self.compacted = True
        emit(
            self.events,
            s,
            "budget_action",
            action="ready_context",
            before=before,
            after=message_chars(view),
            sources=list(self.tables),
        )

    def prepare(self, s, prefix, dispatcher):
        self.ran = False
        if self.target is None:
            q = s.messages[0]["content"]
            stocks = re.findall(r"(?<!\d)\d{6}(?!\d)", q)
            periods = re.findall(r"(\d{4}-01-01)\s*至\s*(\d{4}-12-31)", q)
            if len(stocks) != 1 or len(periods) != 1 or s.parent_id:
                raise ValueError("expected one company and one complete date range")
            self.target = (stocks[0], *periods[0])
        if self.computed or self.limited:
            self.stage = "submit"
            self.limited = True
        elif self.ready:
            self.stage = "compute"
            self._evidence(s)
        else:
            self.stage = "fetch"
        fits = super().prepare(s, prefix, dispatcher)
        emit(
            self.events,
            s,
            "budget_action",
            action="input_gate",
            stage=self.stage,
            ready=self.ready,
            computed=self.computed,
            sources=list(self.tables),
            allowed=fits and not self.limited,
        )
        return fits

    def _inputs_match(self, inputs):
        return (
            self.ready
            and isinstance(inputs, list)
            and all(isinstance(a, str) for a in inputs)
            and len(inputs) == len(self.tables)
            and set(inputs) == {t["artifact_id"] for t in self.tables.values()}
        )

    def refusal(self, s, call):
        refused = super().refusal(s, call)
        if refused:
            return refused
        if self.ran:
            return "先读取计算回执，再单独提交"
        if call.name == self.policy.submit:
            if arguments(call).get("status") != "unable" and not self.computed:
                return "完整计算前不得提交数值"
            return None
        if call.name not in {t["function"]["name"] for t in self.exploration_tools}:
            return "调用不属于当前取数或计算阶段"
        if call.name == self.policy.sandbox and not self._inputs_match(
            arguments(call).get("inputs")
        ):
            return "必须同时使用所需的完整表"
        return None

    def observe(self, call, result):
        super().observe(call, result)
        data = result.data or {}
        args = arguments(call)
        if call.name == self.policy.sandbox:
            self.ran = True
            self.computed = bool(
                result.ok
                and self._inputs_match(args.get("inputs"))
                and not data.get("stdout_truncated")
                and str(data.get("stdout") or "").strip()
            )
            return
        if result.ok and call.name == "load_skill" and data.get("content"):
            self.skills.append(data["content"])
        if call.name not in self.required or not result.ok or not self.target:
            return
        code, start, end = self.target
        col = self.required[call.name]
        rows = (result.summary or {}).get("rows")
        if (
            args.get("codes") != [code]
            or args.get("start_date") != start
            or args.get("end_date") != end
            or col not in (args.get("metrics") or [])
            or not result.artifact_id
            or data.get("truncated") is not False
            or col not in (data.get("fields") or {})
            or code not in (data.get("names") or {})
            or not isinstance(rows, int)
            or rows < 1
            or any(t["artifact_id"] == result.artifact_id for t in self.tables.values())
        ):
            return
        self.tables[call.name] = dict(
            artifact_id=result.artifact_id,
            rows=rows,
            code=code,
            name=data["names"][code],
            start=start,
            end=end,
            columns=["code", "trade_date", col],
            field=data["fields"][col],
        )
