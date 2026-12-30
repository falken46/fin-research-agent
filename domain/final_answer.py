"""交付前格式与口径检查。PB 核验只读取本会话已取得的表格，不接触评测答案。"""

from __future__ import annotations

import json
import math
import re
import statistics
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import pyarrow.parquet as pq

from domain.pb_answer import strict_issues
from harness.artifacts import ArtifactStore
from harness.hooks import HookOutcome
from harness.session import Session

PROTOCOL = re.compile(
    r"<\s*/?\s*(?:[|｜]+\s*(?:DSML|tool[_ ]calls?|function[_ ]calls?)|"
    r"(?:tool_call|function_call|invoke|tool_calls)\b)",
    re.I,
)
PERCENT = re.compile(r"(?<![\d.])(-?\d+(?:\.\d+)?)\s*[%％]")


@dataclass(frozen=True)
class PBProof:
    name: str
    code: str
    start: int
    end: int
    metric: str
    op: str
    hits: int
    total: int
    missing: int
    artifact: str
    yearly_equal: bool

    @property
    def value(self):
        return self.hits / self.total * 100

    def card(self):
        return (
            f"{self.name}（{self.code}），{self.start}—{self.end} 年。日度 PB {self.op} "
            f"各自自然年的 PB {self.metric}，不含等于。按有效交易日计权，"
            f"{self.hits}/{self.total} = {self.value:.2f}%。"
            f"来源为 query_valuation 的 pb 字段，产物 {self.artifact}，"
            f"完整序列已用于 run_python，按原表复核。排除空值 {self.missing} 行。"
            "仅描述该快照，不推断快照外的交易日。"
        )


# 仅支持显式指定线性插值的两类整年问题，不能将未说明插值法的问题解释为同一口径。
QUARTILE_QUERY = re.compile(
    r"(?P<name>[^()]+)\((?P<code>\d{6})\)自(?P<start>\d{4})-01-01至(?P<end>\d{4})-12-31,"
    r"按自然年分别计算日度PB的(?P<metric>[上下]四分位数)\(线性插值\)。请用run_python"
    r"(?:对完整序列计算|读取完整序列,计算)当日PB(?P<op>[<>])当年该统计量的交易日占全部有效交易日的比例。"
    r"忽略缺失值,按交易日计权(?:,注明起止年份。结果用百分数表示,保留两位小数。"
    r"|。请列起止年份(?:、命中数和有效交易日数)?,百分数保留两位小数。)"
)


def pb_request(question: str):
    """只接受本轮有确定语义的单股票、整年区间、严格比较请求。"""
    if "四分位" in question:
        from domain.join_answer import _plain

        match = QUARTILE_QUERY.fullmatch(_plain(question))
        if match and match["start"] <= match["end"]:
            return (
                match["code"],
                int(match["start"]),
                int(match["end"]),
                match["metric"],
                match["op"],
            )
        return None
    codes = re.findall(r"(?<!\d)\d{6}(?!\d)", question)
    years = re.findall(r"(\d{4})-01-01\s*至\s*(\d{4})-12-31", question)
    metrics = re.findall(r"PB\s*的(均值|中位数)", question, re.I)
    ops = re.findall(r"PB\s*([<>])\s*当年", question, re.I)
    if not all(len(part) == 1 for part in (codes, years, metrics, ops)):
        return None
    if "按交易日计权" not in question or "按自然年" not in question:
        return None
    return codes[0], *map(int, years[0]), metrics[0], ops[0]


def annual_statistic(values, metric):
    if metric == "均值":
        return statistics.mean(values)
    if metric == "中位数":
        return statistics.median(values)
    if metric not in ("上四分位数", "下四分位数"):
        raise ValueError("unsupported annual metric")
    ordered = sorted(values)
    # 线性插值采用 (n - 1) * p 的零基位置。单个值的分位数取其自身。
    lo, quarter = divmod((len(ordered) - 1) * (3 if metric == "上四分位数" else 1), 4)
    if not quarter:
        return ordered[lo]
    return ordered[lo] + (ordered[lo + 1] - ordered[lo]) * (quarter / 4)


def proof_from_table(request, name, artifact, rows):
    code, start, end, metric, op = request
    grouped = defaultdict(list)
    seen = set()
    missing = 0
    for row in rows:
        day = date.fromisoformat(str(row["trade_date"])[:10])
        if day in seen or row["code"] != code or not start <= day.year <= end:
            raise ValueError("unexpected series")
        seen.add(day)
        if row["pb"] is None:
            missing += 1
            continue
        value = float(row["pb"])
        if not math.isfinite(value):
            raise ValueError("invalid PB")
        grouped[day.year].append(value)
    if not grouped or set(grouped) != set(range(start, end + 1)):
        raise ValueError("incomplete year coverage")
    hits = total = 0
    ratios = []
    for values in grouped.values():
        threshold = annual_statistic(values, metric)
        count = sum((x > threshold if op == ">" else x < threshold) for x in values)
        hits += count
        total += len(values)
        ratios.append(count / len(values))
    return PBProof(
        name,
        code,
        start,
        end,
        metric,
        op,
        hits,
        total,
        missing,
        artifact,
        math.isclose(statistics.mean(ratios), hits / total, rel_tol=1e-12),
    )


def verified_pb(question: str, trace: list[dict], store: ArtifactStore):
    """沿主会话轨迹连接查询、外置表、真实沙箱输入和成功回执，遇提交即停止。"""
    request = pb_request(question)
    if not request or not trace or trace[0]["payload"].get("question") != question:
        return None
    code, start, end, _, _ = request
    calls = {}
    artifacts = {}
    runs = {}
    for e in trace:
        if e["session_id"] != trace[0]["session_id"]:
            continue
        m = e["payload"]
        key = (e["turn"], m.get("tool_call_id"))
        if e["type"] == "answer_submitted":
            break
        if e["type"] == "tool_call_proposed":
            calls[key] = m
        if e["type"] == "sandbox_executed" and not m.get("rejected") and m["exit_code"] == 0:
            runs[key] = m["inputs"]
        if e["type"] != "tool_finished" or not m["ok"]:
            continue
        fn = calls.get(key)
        result = json.loads(m["content"])
        if not fn or not result.get("ok") or fn["tool"] != m["tool"]:
            continue
        data = result.get("data") or {}
        if fn["tool"] not in ("query_valuation", "run_python"):
            continue
        args = json.loads(fn["arguments"])
        if fn["tool"] == "query_valuation":
            aid = result.get("artifact_id")
            if (
                aid
                and args.get("codes") == [code]
                and args.get("start_date") == f"{start}-01-01"
                and args.get("end_date") == f"{end}-12-31"
                and data.get("truncated") is False
                and "pb" in data.get("fields", {})
                and code in data.get("names", {})
            ):
                artifacts[aid] = (data["names"][code], result["summary"]["rows"])
            continue
        if data.get("stdout_truncated") or runs.get(key) != args.get("inputs", []):
            continue
        for aid in args.get("inputs", []):
            if aid not in artifacts:
                continue
            name, n = artifacts[aid]
            table = pq.read_table(store.table_path(aid), columns=["code", "trade_date", "pb"])
            if table.num_rows != n:
                continue
            proof = proof_from_table(request, name, aid, table.to_pylist())
            # 需有同一输入的成功计算，且标准输出可印证计数或比例。
            nums = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?(?!\d)", data.get("stdout", "")))
            if {str(proof.hits), str(proof.total)} <= nums or any(
                abs(float(x) - proof.value) <= 0.00501 for x in nums
            ):
                return proof
    return None


def problems(
    text: str, proof: PBProof | None = None, *, strict=False, legacy=False, refined=True
) -> list[str]:
    if not text.strip() or PROTOCOL.search(text):
        return ["empty_or_protocol"]
    plain = re.sub(r"[\s*]", "", text)
    bad = []
    if re.search(r"由.{0,25}(?:小于|大于).{0,24}(?:和|及|与)(?:小于|大于)或等于.{0,16}组成", plain):
        bad.append("mixed_comparisons")
    for sentence in re.split(r"[。；;！\n]", text):
        if (
            re.search(r"(?:简单|等权)平均", sentence)
            and re.search(r"等于|相等|完全一致|完全相同", sentence)
            and not re.search(
                r"不相?等|并非|不能|不一定|未必|四舍五入|保留.{0,4}位|舍入后", sentence
            )
            and (
                proof is not None
                and not proof.yearly_equal
                or proof is None
                and "交易日" in text
                and ("计权" in text or "加权" in text)
            )
        ):
            bad.append("unverified_equality")
            break
    if proof and strict and not legacy:
        return bad + strict_issues(text, proof, refined=refined)
    if proof and strict:  # 保留 c1a6e31 已提交的旧版，供冻结重放和同文对照。
        if proof.name not in plain or re.findall(r"(?<!\d)\d{6}(?!\d)", plain) != [proof.code]:
            bad.append("entity")
        if not re.search(rf"{proof.start}年?(?:至|到|[-~—–－～]+){proof.end}年?", plain):
            bad.append("period")
        other = "中位数" if proof.metric == "均值" else "均值"
        if (
            ("PB" not in plain.upper() and "市净率" not in plain)
            or proof.metric not in plain
            or other in plain
        ):
            bad.append("metric")
        sign = r">|高于|大于|超过" if proof.op == ">" else r"<|低于|小于"
        opposite = r"<|低于|小于" if proof.op == ">" else r">|高于|大于|超过"
        if (
            not re.search(sign, plain)
            or re.search(opposite, plain)
            or re.search(
                r"[<>]=|[≤≥]|[大小低高]于或?等于|不[大小低高]于|不超过|含等于|含等值",
                plain.replace("不含等于", "").replace("不含等值", ""),
            )
        ):
            bad.append("comparison")
        if (
            "交易日" not in plain
            or not re.search(r"当年|各自?自然年|所属自然年|各年|逐年|每年", plain)
            or re.search(r"简单平均|年度等权|按年等权|跨年统一|全期统一", plain)
        ):
            bad.append("weighting")
        if not re.search(
            rf"(?<!\d){proof.hits}/{proof.total}(?!\d)", plain.replace(",", "").replace("÷", "/")
        ):
            bad.append("counts")
        numbers = PERCENT.findall(plain)
        if not numbers or any(x != f"{proof.value:.2f}" for x in numbers):
            bad.append("percentage")
    return bad


class FinalCheck:
    def __init__(self, proof=None):
        self.proof = proof

    def __call__(self, answer: str, session: Session):
        issues = problems(answer, self.proof, strict=self.proof is not None)
        details = {"final_check": {"issues": issues}}
        if not issues:
            return HookOutcome(details=details)
        guidance = ""
        if self.proof and "counts" in issues:
            guidance += f"分子和分母请连写为 {self.proof.hits}/{self.proof.total}。"
        if self.proof and "comparison" in issues:
            direction = "严格大于" if self.proof.op == ">" else "严格小于"
            guidance += f"请明确写出日度 PB {direction}当年 PB {self.proof.metric}。"
        return HookOutcome(
            "block" if session.output_revisions else "revise",
            "重新输出可直接阅读的答案，不输出工具标记，不再调用工具。"
            "核对主体、期间、符号、分子分母和百分数。删除未经证明的等式与额外推论。"
            + guidance
            + "检查项 "
            + ", ".join(issues),
            details=details,
        )
